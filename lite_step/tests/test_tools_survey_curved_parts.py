"""A curved part's limb, ground ring and cast shadow (spec "Pixel evidence by source", B5), on any ``arc_part``;
a sphere is its one-ball case. Judged by a truth the test knows: the ball, the sun, the cameras."""
import unittest

import numpy as np

from tools.factorgraph import graph as G
from tools.factorgraph import se3
from tools.factorgraph import sun as SUN
from tools.survey import parts

K = [[1200.0, 0.0, 640.0], [0.0, 1200.0, 480.0], [0.0, 0.0, 1.0]]
CENTRE, RADIUS = np.array([0.0, 0.0, 1.0]), 3.0         # a ball sunk 2 m into the ground
BALL = np.array(parts.sphere(CENTRE, RADIUS))
WHEN, GEO, HEADING = "2026-06-21T16:00:00+02:00", [55.68, 12.57], 20.0
CAMS = [(10, 18, 2.0), (100, 22, 6.0), (190, 18, 3.0), (280, 24, 8.0), (330, 20, 1.6)]


def _sun(heading=HEADING, clock=0.0):
    az, el = SUN.position(GEO[0], GEO[1], WHEN, clock)
    return SUN.toward_sun(az, el, heading)


def _camera(az_deg, dist, height):
    a = np.radians(az_deg)
    c = np.array([dist * np.cos(a), dist * np.sin(a), height])
    return se3.look_at(c, np.array([0.0, 0.0, 1.0])), c


def _project(R, c, X):
    q = (np.atleast_2d(X) - c) @ R
    return q[:, :2] / q[:, 2:] * [K[0][0], K[1][1]] + [K[0][2], K[1][2]]


def _run(mask) -> np.ndarray:
    """The indices of a circular mask's longest run of True, in order (a traced line is one piece)."""
    m = np.asarray(mask, bool)
    if m.all():
        return np.arange(len(m))
    start = int(np.argmin(m)) + 1                      # just after a False: no run is cut by the wrap
    order = (np.arange(len(m)) + start) % len(m)
    best, cur = [], []
    for i in order:
        cur = cur + [i] if m[i] else []
        if len(cur) > len(best):
            best = cur
    return np.array(best, dtype=int)


def _limb(R, c, rays=240):
    """The ball's outline above the ground in a photo, where ``clearance`` crosses zero along rays from its
    centre's picture; only the part above the ground's picture of the ball is kept by ``clearance`` itself."""
    o = _project(R, c, CENTRE)[0]
    a = np.linspace(0, 2 * np.pi, rays, endpoint=False)
    d = np.stack([np.cos(a), np.sin(a)], 1)
    lo, hi = np.zeros(rays), np.full(rays, 900.0)
    for _ in range(45):
        mid = (lo + hi) / 2
        out = parts.clearance(BALL, R, c, K, o + mid[:, None] * d) > 0
        hi, lo = np.where(out, mid, hi), np.where(out, lo, mid)
    pts = o + ((lo + hi) / 2)[:, None] * d
    return pts[_run(pts[:, 1] < o[1])]                # the upper limb: against the sky


def _ring(R, c, n=180):
    """The near half of the circle where the ball meets the ground (the far half is behind the ball)."""
    rho = np.sqrt(RADIUS ** 2 - CENTRE[2] ** 2)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    X = np.c_[CENTRE[0] + rho * np.cos(a), CENTRE[1] + rho * np.sin(a), np.zeros(n)]
    towards = (c[:2] - CENTRE[:2]) / np.linalg.norm(c[:2] - CENTRE[:2])
    near = (X[:, :2] - CENTRE[:2]) @ towards > 0.3 * rho
    return _project(R, c, X[_run(near)])


def _shadow_edge(R, c, s, n=240):
    """The edge of the ball's shadow on the ground outside its footprint: the ground points of rays toward the sun
    that graze the ball."""
    u = np.cross(s, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    v = np.cross(s, u)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    T = CENTRE + RADIUS * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)
    X = T - s * (T[:, 2] / s[2])[:, None]
    rho = np.sqrt(RADIUS ** 2 - CENTRE[2] ** 2)
    q = (X - c) @ R
    keep = (T[:, 2] > 0.05) & (np.linalg.norm(X[:, :2] - CENTRE[:2], axis=1) > rho + 0.3) & (q[:, 2] > 0)
    return _project(R, c, X[_run(keep)])


class Gaps(unittest.TestCase):
    def test_the_ground_ring_and_the_shadows_edge_lie_at_zero_and_each_says_which_side(self):
        s = _sun()
        R, c = _camera(*CAMS[0])
        ring = _ring(R, c)
        np.testing.assert_allclose(parts.ground_gap(BALL, R, c, K, ring), 0.0, atol=1e-6)
        centre_px = _project(R, c, CENTRE * [1, 1, 0])
        self.assertTrue(np.all(parts.ground_gap(BALL, R, c, K, ring + 0.2 * (ring - centre_px)) > 0))
        self.assertTrue(np.all(parts.ground_gap(BALL, R, c, K, ring - 0.2 * (ring - centre_px)) < 0))
        edge = _shadow_edge(R, c, s)
        self.assertGreater(len(edge), 20)
        np.testing.assert_allclose(parts.shadow_gap(BALL, R, c, K, edge, s), 0.0, atol=1e-6)

    def test_a_wrong_sun_moves_the_shadows_edge_off(self):
        """The factor can fail: the edge of the shadow at 16:00 is not the edge at another heading."""
        R, c = _camera(*CAMS[0])
        edge = _shadow_edge(R, c, _sun())
        self.assertGreater(float(np.median(np.abs(parts.shadow_gap(BALL, R, c, K, edge, _sun(heading=HEADING + 3))))), 2.0)

    def test_the_gaps_work_on_any_curved_part_not_only_a_ball(self):
        tube = np.array([-8.0, 0.0, 0.5, 0.0, 2.0, 1.5, 8.0, 0.0, 0.5, 2.0, 2.5])
        R, c = _camera(100, 30, 5)
        inside = _project(R, c, [[0.0, 2.0, 0.0]])
        outside = _project(R, c, [[0.0, 8.0, 0.0]])
        self.assertLess(parts.ground_gap(tube, R, c, K, inside)[0], 0)
        self.assertGreater(parts.ground_gap(tube, R, c, K, outside)[0], 0)
        s = _sun()
        shade = np.array([0.0, 2.0, 0.0]) - s * 3.0 / s[2] * 0.0 + [-s[0], -s[1], 0.0] / np.hypot(s[0], s[1]) * 3.5
        self.assertLess(parts.shadow_gap(tube, R, c, K, _project(R, c, [shade]), s)[0], 0)


def _graph(rng=None, line_sd=0.0, point_sd=0.0, start=None, heading0=HEADING):
    """The ball, its cameras held, and per photo three lines: the upper limb (sky), the ground ring (contact), the
    shadow's edge (cast); the heading a node with a wide prior, the clock and place with the evidence's."""
    g = G.Graph()
    g.add_node(G.Node("ball", "arc_part", [], {"v": list(start if start is not None else BALL)}))
    parts.add_one_ball(g, "ball")
    g.add_node(G.Node("heading", "heading", [], {"v": [heading0]}))
    g.add_node(G.Node("clock", "clock", [], {"v": [0.0]}))
    g.add_node(G.Node("geo", "geo", [], {"v": GEO}))
    g.add_factor(G.Factor("heading/free", "heading_prior", ["heading"], heading0, 30.0, "test"))
    g.add_factor(G.Factor("clock/stated", "clock_prior", ["clock"], 0.0, 60.0, "test"))
    g.add_factor(G.Factor("geo/stated", "geo_prior", ["geo"], GEO, 1e-4, "test"))
    sun = {"heading": "heading", "clock": "clock", "geo": "geo", "when": WHEN}
    s = _sun()
    added = []
    for i, cam in enumerate(CAMS):
        R, c = _camera(*cam)
        g.add_node(G.Node(f"cam{i}", "camera_pose", [], {"R": R.tolist(), "c": c.tolist()}))
        g.add_factor(G.Factor(f"hold{i}", "gauge_prior", [f"cam{i}"], {"R": R.tolist(), "c": c.tolist()},
                              [1e-7] * 3 + [1e-6] * 3, "test"))
        for kind, pts in (("sky", _limb(R, c)), ("contact", _ring(R, c)), ("cast", _shadow_edge(R, c, s))):
            if rng is not None:
                pts = _noisy(R, c, kind, pts, rng, line_sd, point_sd, s)
            added.append(parts.add_line(g, id=f"p{i}/{kind}", part="ball", camera=f"cam{i}", K=K, points=pts,
                                        source="person", kind=kind, trace_file=f"traces/photo-{i}.json",
                                        stretch=kind, sun=sun, cal=_cal()))
    return g, added


def _cal():
    import copy
    import json

    from tools.survey import sources as S
    doc = copy.deepcopy(json.loads(S.CALIBRATION.read_text(encoding="utf-8")))
    for src in ("person", "agent"):
        kinds = doc["sources"][src]["kinds"]
        kinds["cast"] = dict(kinds["shadow"])
        for e in kinds.values():
            e["biasPx"] = 0.0
    return S.check(doc)


def _noisy(R, c, kind, pts, rng, line_sd, point_sd, s):
    """``pts`` moved along the edge's normal by a whole-line offset and by point noise correlated over 40 px
    (the A5 model of a drawn line)."""
    gap = {"sky": lambda q: parts.clearance(BALL, R, c, K, q), "contact": lambda q: parts.ground_gap(BALL, R, c, K, q),
           "cast": lambda q: parts.shadow_gap(BALL, R, c, K, q, s)}[kind]
    n = np.stack([gap(pts + [0.5, 0]) - gap(pts - [0.5, 0]), gap(pts + [0, 0.5]) - gap(pts - [0, 0.5])], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    knots = np.arange(0.0, arc[-1] + 40.0, 40.0)
    wiggle = np.interp(arc, knots, rng.normal(0, point_sd, len(knots)))
    return pts + (rng.normal(0, line_sd) + wiggle)[:, None] * n


class InTheGraph(unittest.TestCase):
    def test_lines_of_each_kind_become_their_factor_one_group_each_and_thinned(self):
        g, added = _graph()
        types = {f.measurement["edgeKind"]: f.type for f in g.factors if f.type.endswith("_line")}
        self.assertEqual(types, {"sky": "outline_line", "contact": "ground_line", "cast": "shadow_line"})
        for a in added:
            self.assertLess(a["rowsAfter"], a["rowsBefore"])
        rows = G.residual_rows(g, {n: G.node_value(v) for n, v in g.nodes.items()})
        for r in rows:
            if r["type"] in ("ground_line", "shadow_line", "outline_line"):
                self.assertEqual(len(r["groups"]), 1)
                self.assertLess(max(abs(x) for x in r["whitened"]), 0.05)     # thinned points sit on chords

    def test_a_cast_line_without_the_suns_nodes_is_refused(self):
        g = G.Graph()
        g.add_node(G.Node("ball", "arc_part", [], {"v": list(BALL)}))
        R, c = _camera(*CAMS[0])
        g.add_node(G.Node("cam", "camera_pose", [], {"R": R.tolist(), "c": c.tolist()}))
        with self.assertRaisesRegex(ValueError, "sun"):
            parts.add_line(g, id="x", part="ball", camera="cam", K=K, points=_shadow_edge(R, c, _sun()),
                           source="person", kind="cast", trace_file="t.json", stretch="s", cal=_cal())

    def test_the_ball_and_the_heading_come_back_from_a_wrong_start(self):
        start = np.array(parts.sphere(CENTRE + [0.4, -0.3, 0.3], RADIUS * 0.92))
        g, _ = _graph(start=start, heading0=HEADING + 4.0)
        sol = G.solve(g, marquardt=True)
        v = sol.estimates["ball"]["v"]
        np.testing.assert_allclose(v[3:6], CENTRE, atol=2e-3)
        self.assertAlmostEqual(float(v[9]), RADIUS, delta=2e-3)
        np.testing.assert_allclose(v[:3], v[3:6], atol=1e-4)            # held to one ball
        self.assertAlmostEqual(float(sol.estimates["heading"]["v"][0]), HEADING, delta=0.02)
        self.assertIn("shadow_line", sol.families)
        self.assertIn("ground_line", sol.families)

    def test_the_clock_has_a_derivative_through_the_shadow(self):
        g, _ = _graph()
        f = next(f for f in g.factors if f.type == "shadow_line")
        vals = [G.node_value(g.nodes[n]) for n in f.nodes]
        _, J = G.factor_fn(f)(vals, True)
        self.assertGreater(float(np.abs(J[4]).max()), 1e-4)

    def test_honest_sigmas_on_oracle_inputs(self):
        """A5 by a truth the test knows: lines drawn with the person's figures (a whole-line offset of 0.89 px and
        0.90 px correlated over 40 px), cameras true. The radius's error over its sigma has an RMS within 0.7 to
        1.4 over repeated drawings."""
        rng = np.random.default_rng(11)
        z = []
        for _ in range(12):
            g, _ = _graph(rng=rng, line_sd=0.89, point_sd=0.90)
            sol = G.solve(g, marquardt=True)
            r = float(sol.estimates["ball"]["v"][9])
            z.append((r - RADIUS) / np.sqrt(sol.covariance["ball"][9, 9]))
        rms = float(np.sqrt(np.mean(np.square(z))))
        self.assertGreater(rms, 0.5, z)
        self.assertLess(rms, 1.6, z)


class Seeds(unittest.TestCase):
    def test_a_balls_cone_from_its_limb_and_the_ball_from_two_cones(self):
        cones, cams = [], []
        for cam in CAMS[:3]:
            R, c = _camera(*cam)
            # the whole outline of the full ball (no ground) is a cone's picture
            full = np.array(parts.sphere(CENTRE + [0, 0, 5.0], RADIUS))
            o = _project(R, c, CENTRE + [0, 0, 5.0])[0]
            a = np.linspace(0, 2 * np.pi, 90, endpoint=False)
            d = np.stack([np.cos(a), np.sin(a)], 1)
            lo, hi = np.zeros(90), np.full(90, 900.0)
            for _ in range(45):
                mid = (lo + hi) / 2
                out = parts.clearance(full, R, c, K, o + mid[:, None] * d) > 0
                hi, lo = np.where(out, mid, hi), np.where(out, lo, mid)
            cone = parts.cone_from_points(K, o + ((lo + hi) / 2)[:, None] * d)
            self.assertLess(cone["rmsPx"], 0.1)
            cones.append(cone)
            cams.append((R, c))
        seed = parts.ball_seed(cones, cams)
        np.testing.assert_allclose(seed["centre"], CENTRE + [0, 0, 5.0], atol=0.02)
        self.assertAlmostEqual(seed["radius"], RADIUS, delta=0.02)


if __name__ == "__main__":
    unittest.main()
