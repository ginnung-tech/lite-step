"""A model's level as an unknown height: its corners keep their plan place and follow one offset.

A model built from plans has a level's height from a drawing, a book or a guess. When photos see that level's
corners, the solve can say whether the height holds. Each corner of a freed level is a point held by
``corner_on_level`` to the model's corner: in plan by the model's sigma, in height to the level's ``level_offset``
node (one per level, a shift in metres), which ``level_prior`` holds to 0 by a wide sigma. The offset's estimate
and its sigma are the finding; a corner that alone wants to move is a reading to check, not a level.

- ``level_offset`` (node, 1 number, metres).
- ``corner_on_level`` (factor, 3 rows, metres; nodes ``point, level_offset``): measurement the model's corner
  ``[x, y, z]``; sigma ``[plan, plan, onLevel]``. Kind ``prior``.
- ``level_prior`` (factor, 1 row, metres; node ``level_offset``): measurement the offset the model says (0). Kind
  ``prior``.

First used on the ESB (2026-12-14): its 81st-floor setback came out 2.0 +- 0.75 m above the model from 11 photos.
"""

from __future__ import annotations

import numpy as np

from tools.factorgraph import graph as G

#: a corner of a level sits on it, to within the parapet's own unevenness
ON_LEVEL_SIGMA_M = 0.25


def _corner_on_level_fn(f):
    p0 = np.asarray(f.measurement, dtype=np.float64)

    def fn(vals, with_jac):
        p, dz = np.asarray(vals[0], float), float(np.asarray(vals[1]).ravel()[0])
        e = p - p0 - np.array([0.0, 0.0, dz])
        return e, ([np.eye(3), np.array([[0.0], [0.0], [-1.0]])] if with_jac else None)
    return fn


def _level_prior_fn(f):
    def fn(vals, with_jac):
        return np.asarray(vals[0], float).ravel() - float(f.measurement), ([np.eye(1)] if with_jac else None)
    return fn


def register() -> None:
    """Add the level types (safe to call again)."""
    G.register_node_type("level_offset", 1)
    G.register_factor_type("corner_on_level", _corner_on_level_fn, 3, default_kind="prior")
    G.register_factor_type("level_prior", _level_prior_fn, 1, default_kind="prior")


register()


def free(graph: G.Graph, level: str, sigma_m: float, source: str) -> str:
    """The node of a freed level (made once), held to the model's height by ``sigma_m``. Returns its id."""
    lid = f"level/{level}"
    if lid not in graph.nodes:
        graph.add_node(G.Node(lid, "level_offset", [source], {"v": [0.0]}))
        graph.add_factor(G.Factor(f"model/{lid}", "level_prior", [lid], 0.0, float(sigma_m),
                                  f"{source}: the height of level {level}, freed", kind="prior"))
    return lid


def corner(graph: G.Graph, point: str, level: str, model_xyz, plan_sigma_m: float, source: str) -> G.Factor:
    """Hold ``point`` to the model's corner ``model_xyz`` in plan and to its freed level's height."""
    lid = f"level/{level}"
    if lid not in graph.nodes:
        raise ValueError(f"level {level} is not freed: call levels.free first")
    f = G.Factor(f"model/{point}", "corner_on_level", [point, lid], [float(v) for v in model_xyz],
                 [float(plan_sigma_m), float(plan_sigma_m), ON_LEVEL_SIGMA_M], f"{source}, on level {level}",
                 kind="prior")
    graph.add_factor(f)
    return f
