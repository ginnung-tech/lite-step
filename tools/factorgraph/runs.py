"""A video run in the factor graph: many frames, one tie to the site.

A SLAM or a multi-view pass gives a run's cameras in a frame and scale of its own. Within the run the cameras
are known to each other closely (that is what SLAM measures); where the whole run sits on the site is one
unknown, and it is far less certain. So a run enters the graph as:

- one ``run_tie`` node, 7 numbers: site = scale * Exp(w) @ run + t, held as ``[w (3, rad), t (3, m), ln scale]``;
- ``run_prior``: where an alignment put the run, with that alignment's error (its residuals, not a guess);
- per chosen frame a ``camera_pose`` node and a ``run_member`` factor: the camera sits where the tie puts the
  run's own camera, to within the run's internal error (small). Every photo factor there is (a reprojection, a
  part's outline, a horizon) then works on a video frame as on a still, and what all the frames see moves the
  one tie together;
- ``run_point``: a point of the run's cloud is a named point of the graph, through the same tie. A cloud made
  from a run's frames shares that run's scale and tie error: hang it on the run's tie, never on the site.

The count of evidence is honest this way. Twenty frames of one run are twenty views of the shape, but one
statement about where the run is. Give each frame a camera of its own with a loose prior and the graph
forgets the frames belong together; give each a tight prior on the site and it believes the tie twenty times.

``pick_frames`` chooses frames by new viewing direction, for the solve and for slides alike.
"""

from __future__ import annotations

import numpy as np

from tools.factorgraph import graph as G
from tools.factorgraph import lm



def tie_value(R, t, scale: float) -> list[float]:
    """The ``run_tie`` node's 7 numbers for ``site = scale * R @ run + t``."""
    return [*lm.so3_log(np.asarray(R, float)), *np.asarray(t, float), float(np.log(scale))]


def tie_parts(v) -> tuple[np.ndarray, np.ndarray, float]:
    """``(R, t, scale)`` of a ``run_tie`` value."""
    v = np.asarray(v, float)
    return lm.so3_exp(v[:3]), v[3:6], float(np.exp(v[6]))


def to_site(v, x) -> np.ndarray:
    """Points of the run (N x 3 or 3) on the site."""
    R, t, s = tie_parts(v)
    return s * np.asarray(x, float) @ R.T + t


def camera_on_site(v, R_run, c_run) -> tuple[np.ndarray, np.ndarray]:
    """A run's camera (camera-to-run rotation, centre in the run) as the graph's ``camera_pose`` ``(R, c)``."""
    R, t, s = tie_parts(v)
    return R @ np.asarray(R_run, float), s * R @ np.asarray(c_run, float) + t


def _member_fn(f):
    Rr, cr = np.asarray(f.measurement["R"], float), np.asarray(f.measurement["c"], float)

    def err(vals):
        tie, (R, c) = vals
        Rp, cp = camera_on_site(tie, Rr, cr)
        return lm.pose_log(Rp.T @ R, Rp.T @ (c - cp))
    return G.numeric_factor(err, ("run_tie", "camera_pose"))


def _point_fn(f):
    p = np.asarray(f.measurement["p"], float)
    return G.numeric_factor(lambda vals: to_site(vals[0], p) - vals[1], ("run_tie", "vec"))


def _prior_fn(f):
    Rm, tm = np.asarray(f.measurement["R"], float), np.asarray(f.measurement["t"], float)
    ls = float(np.log(f.measurement["scale"]))

    def err(vals):
        R, t, s = tie_parts(vals[0])
        return np.array([*lm.so3_log(Rm.T @ R), *(t - tm), np.log(s) - ls])
    return G.numeric_factor(err, ("run_tie",))


def register() -> None:
    """Add the run's node and factor types to the factor graph (safe to call again)."""
    G.register_node_type("run_tie", 7)
    #: {"R": camera-to-run 3 x 3, "c": centre in the run}; nodes: run_tie, camera_pose; sigma: 3 x rad, 3 x m (site)
    G.register_factor_type("run_member", _member_fn, 6)
    #: {"p": [x, y, z] in the run}; nodes: run_tie, a point; sigma: m (site)
    G.register_factor_type("run_point", _point_fn, 3)
    #: {"R", "t", "scale"}: site = scale * R @ run + t; node: run_tie; sigma: 3 x rad, 3 x m, 1 x ln scale
    G.register_factor_type("run_prior", _prior_fn, 7, default_kind="prior")


register()


def tie_sigma(pos_resid_m: float, rot_resid_deg: float, extent_m: float, frames: int) -> list[float]:
    """A tie's seven sigmas from its alignment's own residuals: the median position and rotation residual of the
    ``frames`` shared cameras, and the extent of their centres. A rotation is no better known than the position
    residual over the extent allows (a short track turns freely about itself); nor is the scale. Not divided by
    the square root of the frame count: neighbouring frames of one pass share their error."""
    if frames < 3 or extent_m <= 0:
        raise ValueError("a tie needs at least 3 shared frames and an extent")
    rot = max(np.radians(rot_resid_deg), pos_resid_m / extent_m)
    return [rot] * 3 + [float(pos_resid_m)] * 3 + [float(pos_resid_m / extent_m)]


def add_run(graph: G.Graph, run: str, tie: dict, frames: list[dict], *, tie_sigmas: list[float],
            member_sigma: tuple[float, float], source: str, evidence: list[str] | None = None) -> list[str]:
    """Put a run in the graph. ``tie``: ``{"R", "t", "scale"}`` from its alignment. ``frames``: ``[{"id", "R":
    camera-to-run, "c": centre in the run}]`` (the chosen ones). ``tie_sigmas``: seven (``tie_sigma``).
    ``member_sigma``: ``(rad, m on the site)``, the run's internal error per frame, from the SLAM's own report.
    Returns the camera node ids (``<run>/<frame id>``), to hang photo factors on."""
    ev = evidence or [source]
    v = tie_value(tie["R"], tie["t"], tie["scale"])
    graph.add_node(G.Node(f"run:{run}", "run_tie", ev, {"v": v}))
    graph.add_factor(G.Factor(f"run:{run}~alignment", "run_prior", [f"run:{run}"],
                              {"R": np.asarray(tie["R"], float).tolist(), "t": list(map(float, tie["t"])),
                               "scale": float(tie["scale"])}, list(map(float, tie_sigmas)), source))
    ids = []
    for fr in frames:
        R, c = camera_on_site(v, fr["R"], fr["c"])
        cid = f"{run}/{fr['id']}"
        graph.add_node(G.Node(cid, "camera_pose", ev, {"R": R.tolist(), "c": c.tolist()}))
        graph.add_factor(G.Factor(f"{cid}~in-run", "run_member", [f"run:{run}", cid],
                                  {"R": np.asarray(fr["R"], float).tolist(), "c": list(map(float, fr["c"]))},
                                  [member_sigma[0]] * 3 + [member_sigma[1]] * 3, source))
        ids.append(cid)
    return ids


def _directions(centres, forwards, target) -> np.ndarray:
    """Unit directions from the subject to each camera (or the reverse of each viewing direction)."""
    C, F = np.atleast_2d(np.asarray(centres, float)), np.atleast_2d(np.asarray(forwards, float))
    d = (C - np.asarray(target, float)) if target is not None else -F
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)


def pick_frames(centres, forwards, k: int, *, target=None, min_deg: float = 0.0) -> list[int]:
    """Indices of up to ``k`` frames that see the subject from the most different directions.

    ``centres`` (N x 3) and ``forwards`` (N x 3, each camera's viewing direction) in one frame. With ``target``
    (a point of the subject) the direction is from the target to the camera; without, the reverse of the
    viewing direction. Greedy: the first frame, then always the frame farthest (in angle) from every one
    chosen, until ``k`` or until the next is nearer than ``min_deg`` to one chosen (a new frame that shows
    nothing new is left out)."""
    d = _directions(centres, forwards, target)
    chosen = [0]
    near = np.degrees(np.arccos(np.clip(d @ d[0], -1, 1)))
    while len(chosen) < min(k, len(d)):
        i = int(np.argmax(near))
        if near[i] <= max(min_deg, 1e-9):
            break
        chosen.append(i)
        near = np.minimum(near, np.degrees(np.arccos(np.clip(d @ d[i], -1, 1))))
    return sorted(chosen)


def held_out(centres, forwards, used, k: int, *, target=None) -> list[tuple[int, float]]:
    """Up to ``k`` frames the solve did not use, to check the fit where it was least supported.

    ``used`` are the indices the solve held. Greedy like ``pick_frames``, but starting from every used frame:
    always the unused frame farthest (in angle) from every frame used or already picked. Returns
    ``(index, degrees to the nearest used frame)``, farthest first. Project the model into these frames before
    the deck: an outline that misses there by more than the solve's own residuals means the fit is not done."""
    d = _directions(centres, forwards, target)
    used = sorted({int(i) for i in used})
    if not used:
        raise ValueError("held_out needs the frames the solve used")
    if min(used) < 0 or max(used) >= len(d):
        raise ValueError(f"a used index is outside the {len(d)} frames")
    cos = np.clip(d @ d[used].T, -1, 1)
    to_used = np.degrees(np.arccos(cos.max(axis=1)))          # nearest used frame, per frame
    near = to_used.copy()
    near[used] = -1.0
    out: list[tuple[int, float]] = []
    while len(out) < k:
        i = int(np.argmax(near))
        if near[i] < 0:
            break
        out.append((i, float(to_used[i])))
        near = np.minimum(near, np.degrees(np.arccos(np.clip(d @ d[i], -1, 1))))
        near[i] = -1.0
        near[used] = -1.0
    return out
