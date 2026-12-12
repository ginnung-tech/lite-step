"""A video run in the factor graph: one tie for all its frames (tools/factorgraph/runs.py)."""

import unittest

import numpy as np

from tools.factorgraph import graph as G
from tools.factorgraph import lm
from tools.factorgraph import runs

K = [[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]]
POINTS = np.array([[0, 0, 0], [8, 0, 0], [8, 6, 0], [0, 6, 0], [1, 1, 5], [7, 2, 7], [4, 5, 9], [2, 4, 3.0]])


def _look(c, target):
    z = target - c
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], axis=1)                     # camera to site


def _scene(n=10, seed=0):
    """A run of n frames on an arc round the points; its own frame is the site turned, moved and scaled."""
    rng = np.random.default_rng(seed)
    Rt, tt, st = lm.so3_exp([0.2, -0.4, 1.1]), np.array([30.0, -12.0, 4.0]), 7.5
    site = []
    for a in np.linspace(-0.9, 0.9, n):
        c = np.array([4 + 40 * np.sin(a), 3 - 40 * np.cos(a), 6 + 3 * a])
        site.append((_look(c, np.array([4.0, 3.0, 3.0])), c))
    frames = [{"id": f"{i:03d}", "R": (Rt.T @ R).tolist(), "c": (Rt.T @ (c - tt) / st).tolist()}
              for i, (R, c) in enumerate(site)]
    return {"R": Rt, "t": tt, "scale": st}, frames, site, rng


def _graph(tie, frames, site, rng, *, tie_off, controls=(0, 1, 2, 3), px=0.5):
    g = G.Graph()
    start = {"R": lm.so3_exp(tie_off[:3]) @ tie["R"], "t": tie["t"] + tie_off[3:6], "scale": tie["scale"] * np.exp(tie_off[6])}
    cams = runs.add_run(g, "main", start, frames, tie_sigmas=[0.05] * 3 + [3.0] * 3 + [0.05],
                        member_sigma=(np.radians(0.05), 0.05), source="test alignment")
    for j, p in enumerate(POINTS):
        g.add_node(G.Node(f"p{j}", "tie_point", ["test"], {"p": (p + rng.normal(0, 0.3, 3)).tolist()}))
        if j in controls:
            g.add_factor(G.Factor(f"p{j}~survey", "control_prior", [f"p{j}"], p.tolist(), 0.01, "test survey"))
        for cid, (R, c) in zip(cams, site):
            uv, _ = G.project(K, R, c, p)
            g.add_factor(G.Factor(f"{cid}~p{j}", "reprojection", [cid, f"p{j}"], (uv + rng.normal(0, px, 2)).tolist(),
                                  px, "test detection", K=K))
    return g, cams


class RunTie(unittest.TestCase):
    def test_what_the_frames_see_moves_the_one_tie(self):
        tie, frames, site, rng = _scene()
        off = np.array([0.03, -0.02, 0.04, 2.0, -1.5, 1.0, 0.03])       # the alignment was this far out
        g, cams = _graph(tie, frames, site, rng, tie_off=off)
        sol = G.solve(g, marquardt=True)
        self.assertTrue(sol.converged, sol.message)
        R, t, s = runs.tie_parts(sol.estimates["run:main"]["v"])
        self.assertLess(np.degrees(np.linalg.norm(lm.so3_log(tie["R"].T @ R))), 0.1)
        self.assertLess(np.linalg.norm(t - tie["t"]), 0.15)
        self.assertLess(abs(s / tie["scale"] - 1), 0.003)
        for cid, (Rs, cs) in zip(cams, site):
            self.assertLess(np.linalg.norm(np.asarray(sol.estimates[cid]["c"]) - cs), 0.15, cid)
        for j, p in enumerate(POINTS):
            self.assertLess(np.linalg.norm(np.asarray(sol.estimates[f"p{j}"]["p"]) - p), 0.1, j)

    def test_the_frames_stay_a_run(self):
        """Each frame keeps its place among the others to within the run's own error, wherever the tie goes."""
        tie, frames, site, rng = _scene()
        g, cams = _graph(tie, frames, site, rng, tie_off=np.array([0.05, 0.05, -0.05, 3.0, 3.0, -2.0, 0.05]))
        sol = G.solve(g, marquardt=True)
        v = sol.estimates["run:main"]["v"]
        for cid, fr in zip(cams, frames):
            _, c = runs.camera_on_site(v, fr["R"], fr["c"])
            self.assertLess(np.linalg.norm(np.asarray(sol.estimates[cid]["c"]) - c), 0.1, cid)

    def test_a_run_is_one_statement_about_where_it_is(self):
        tie, frames, site, rng = _scene()
        g, _ = _graph(tie, frames, site, rng, tie_off=np.zeros(7))
        fam = G.solve(g, marquardt=True).families
        self.assertEqual(fam["run_prior"]["factors"], 1)
        self.assertEqual(fam["run_prior"]["kind"], "prior")
        self.assertEqual(fam["run_member"]["factors"], len(frames))

    def test_a_cloud_point_goes_through_the_runs_tie(self):
        """With no control on the site but the run's cloud naming three points, the points follow the tie."""
        tie, frames, site, rng = _scene()
        g, _ = _graph(tie, frames, site, rng, tie_off=np.zeros(7), controls=())
        for j in (4, 5, 6):
            in_run = tie["R"].T @ (POINTS[j] - tie["t"]) / tie["scale"]
            g.add_factor(G.Factor(f"p{j}~cloud", "run_point", ["run:main", f"p{j}"], {"p": in_run.tolist()}, 0.2,
                                  "test cloud"))
        sol = G.solve(g, marquardt=True)
        self.assertTrue(sol.converged, sol.message)
        for j, p in enumerate(POINTS):
            self.assertLess(np.linalg.norm(np.asarray(sol.estimates[f"p{j}"]["p"]) - p), 0.5, j)
        self.assertEqual(sol.families["run_point"]["outsideGate"], 0)


class Helpers(unittest.TestCase):
    def test_tie_value_and_back(self):
        R, t = lm.so3_exp([0.3, 0.2, -0.5]), np.array([1.0, 2.0, 3.0])
        R2, t2, s2 = runs.tie_parts(runs.tie_value(R, t, 4.0))
        np.testing.assert_allclose(R2, R, atol=1e-12)
        np.testing.assert_allclose(t2, t)
        self.assertAlmostEqual(s2, 4.0)
        np.testing.assert_allclose(runs.to_site(runs.tie_value(R, t, 4.0), [1.0, 0, 0]), 4 * R[:, 0] + t)

    def test_tie_sigma_comes_from_the_alignment(self):
        s = runs.tie_sigma(0.5, 0.2, 25.0, 8)
        self.assertAlmostEqual(s[0], 0.5 / 25.0)                        # a short track turns freely about itself
        self.assertEqual(s[3:6], [0.5] * 3)
        self.assertAlmostEqual(s[6], 0.02)
        self.assertAlmostEqual(runs.tie_sigma(0.5, 5.0, 250.0, 8)[0], np.radians(5.0))
        with self.assertRaises(ValueError):
            runs.tie_sigma(0.5, 0.2, 25.0, 2)

    def test_pick_frames_takes_new_directions(self):
        ang = np.radians([0, 1, 2, 3, 90, 91, 180, 181, 182, 270])
        C = np.stack([50 * np.cos(ang), 50 * np.sin(ang), np.full(len(ang), 10.0)], axis=1)
        F = -C / np.linalg.norm(C, axis=1, keepdims=True)
        got = runs.pick_frames(C, F, 4, target=[0, 0, 10.0])
        self.assertEqual(len(got), 4)
        quarters = sorted({int(round(np.degrees(ang[i]) / 90.0)) % 4 for i in got})
        self.assertEqual(quarters, [0, 1, 2, 3])
        self.assertEqual(len(runs.pick_frames(C[:4], F[:4], 4, target=[0, 0, 10.0], min_deg=5.0)), 1)

    def test_held_out_frames_are_the_ones_farthest_from_the_solve(self):
        ang = np.radians([0, 1, 2, 3, 90, 91, 180, 181, 182, 270])
        C = np.stack([50 * np.cos(ang), 50 * np.sin(ang), np.full(len(ang), 10.0)], axis=1)
        F = -C / np.linalg.norm(C, axis=1, keepdims=True)
        got = runs.held_out(C, F, [0, 4], 2, target=[0, 0, 10.0])
        self.assertEqual(len(got), 2)
        self.assertEqual(got[0][0], 8)                                 # the far side first: 92 degrees from 90
        self.assertAlmostEqual(got[0][1], 92.0, delta=1e-6)
        self.assertEqual(got[1][0], 9)                                 # then the quarter nobody used
        self.assertNotIn(0, [i for i, _ in got])
        self.assertNotIn(4, [i for i, _ in got])

    def test_held_out_stops_when_every_frame_was_used_and_refuses_no_solve(self):
        C = np.array([[50.0, 0, 10], [0, 50.0, 10]])
        F = -C / np.linalg.norm(C, axis=1, keepdims=True)
        self.assertEqual(runs.held_out(C, F, [0, 1], 3), [])
        with self.assertRaises(ValueError):
            runs.held_out(C, F, [], 1)
        with self.assertRaises(ValueError):
            runs.held_out(C, F, [5], 1)


if __name__ == "__main__":
    unittest.main()
