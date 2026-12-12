"""A visible part (tools/survey/parts.py): its reach and outline against a brute-force picture of its balls, the
horizon, and a fit through the factor graph."""
import unittest

import numpy as np

try:
    import scipy  # noqa: F401
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

if HAVE:
    from tools.factorgraph import graph as G
    from tools.factorgraph import lm
    from tools.factorgraph import se3
    from tools.survey import parts

K = [[1400.0, 0.0, 800.0], [0.0, 1400.0, 500.0], [0.0, 0.0, 1.0]]
#: a back out of the ground and into it again; a neck that ends in a free tip
BACK = np.array([-17.0, 2.0, -6.0, 0.0, 0.0, 3.0, 16.0, -3.0, -8.0, 6.0, 7.5])
NECK = np.array([0.0, 0.0, -9.0, 12.0, 2.0, 10.0, 30.0, 3.0, 22.0, 7.0, 4.5])


def _camera(az_deg, dist, height, target=(5.0, 0.0, 4.0)):
    a = np.radians(az_deg)
    c = np.array([dist * np.cos(a), dist * np.sin(a), height])
    return se3.look_at(c, np.asarray(target)), c


def _picture(part, R, c, n=60000, seed=0):
    """Pixels of points on the part's balls above the ground (brute force)."""
    P, r = parts.balls(part)
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    out = []
    for p, rad in zip(P, r):
        x = p + rad * u
        x = x[x[:, 2] >= 0]
        q = (x - c) @ R
        out.append(q[:, :2] / q[:, 2:] * [K[0][0], K[1][1]] + [K[0][2], K[1][2]])
    return np.concatenate(out)


@unittest.skipUnless(HAVE, "needs scipy")
class Part(unittest.TestCase):
    def test_reach_and_outline_agree_with_a_brute_force_picture(self):
        dirs = parts.directions(16)
        for part in (BACK, NECK):
            for az, dist, h in ((20, 180, 1.7), (140, 230, 60.0), (-95, 150, 1.7)):
                R, c = _camera(az, dist, h)
                pix = _picture(part, R, c)
                seen = parts.observed_support(pix, dirs)
                got = parts.support(part, R, c, K, dirs)
                self.assertLess(np.abs(got - seen).max(), 0.6, f"reach, camera {az}")   # the sampled ground cut is coarse
                self.assertTrue(np.all(got >= seen - 1e-6), "the exact reach is never inside the sampled one")
                tip = pix[(pix @ dirs.T).argmax(axis=0)]         # the picture's farthest point in each direction
                on = parts.clearance(part, R, c, K, tip)
                self.assertLess(np.abs(on).max(), 0.4, f"outline, camera {az}")
                np.testing.assert_allclose(parts.clearance(part, R, c, K, tip + 3 * dirs), on + 3, atol=0.5)
                inside = parts.clearance(part, R, c, K, tip - 3 * dirs)
                self.assertTrue(np.all(inside < 1.5))               # near the ground line a step in can step out
                sky = dirs[:, 1] < -0.5                          # image y runs down: the outline against the sky
                np.testing.assert_allclose(inside[sky], on[sky] - 3, atol=0.5)

    def test_the_ground_cuts_the_part(self):
        R, c = _camera(20, 180, 1.7)
        down = np.array([[0.0, 1.0]])                            # image y runs down: the reach towards the ground
        cut = parts.support(BACK, R, c, K, down)[0]
        q = (np.array([0.0, 0.0, 0.0]) - c) @ R                  # the ground under the part's middle
        ground_line = K[1][1] * q[1] / q[2] + K[1][2]
        self.assertLess(abs(cut - ground_line), 4.0, "it ends at the ground, not at the ball's underside")
        self.assertGreater(K[1][1] * 3.0 / 180, 20.0)            # the ball's underside would be 20 px lower
        buried = BACK.copy()
        buried[[2, 5, 8]] = -30.0
        self.assertTrue(np.all(np.isneginf(parts.support(buried, R, c, K, down))))

    def test_the_horizon_gives_pitch_and_roll(self):
        R, c = _camera(20, 180, 1.7)
        far = np.array([[1e7 * np.cos(a), 1e7 * np.sin(a), 0.0] for a in np.radians([195, 200, 205])])
        q = (far - c) @ R
        pix = q[:, :2] / q[:, 2:] * [K[0][0], K[1][1]] + [K[0][2], K[1][2]]
        np.testing.assert_allclose(parts.horizon_error(R, c, K, pix), 0.0, atol=0.01)
        from tools.factorgraph import lm
        R2, _ = lm.retract("pose", (R, c), np.array([np.radians(0.5), 0, 0, 0, 0, 0]))   # 0.5 degrees of pitch
        self.assertAlmostEqual(abs(parts.horizon_error(R2, c, K, pix[1:2])[0]), 1400 * np.radians(0.5), delta=0.5)
        self.assertGreater(parts.horizon_error(R, np.array([0, 0, 100.0]), K, pix[1:2], earth=True)[0], 7.0)

    def test_a_part_is_fitted_through_the_graph_from_reach_then_outline(self):
        dirs = parts.directions(16)
        cams = [_camera(az, dist, h) for az, dist, h in ((20, 180, 1.7), (140, 230, 60.0), (-95, 150, 1.7),
                                                         (75, 200, 1.7))]
        start = BACK + np.array([3, -2, 1, 2, 2, 1.5, -3, 2, 1, 1.0, -1.0])
        g = G.Graph()
        g.add_node(G.Node("back", "arc_part", [], {"v": start.tolist()}))
        g.add_factor(G.Factor("tame", "part_prior", ["back"], {"value": start.tolist()}, [15.0] * 9 + [5.0] * 2,
                              "test"))                           # the buried ends: no photo holds them
        for i, (R, c) in enumerate(cams):
            g.add_node(G.Node(f"cam{i}", "camera_pose", [], {"R": R.tolist(), "c": c.tolist()}))
            g.add_factor(G.Factor(f"hold{i}", "gauge_prior", [f"cam{i}"], {"R": R.tolist(), "c": c.tolist()},
                                  [1e-5] * 3 + [1e-3] * 3, "test"))
            pix = _picture(BACK, R, c, n=20000, seed=i)
            g.add_factor(G.Factor(f"reach{i}", "part_support", ["back", f"cam{i}"],
                                  {"dirs": dirs.tolist(), "reach": parts.observed_support(pix, dirs).tolist()},
                                  1.0, "test", K=K, kind="uncalibrated"))
        sol = G.solve(g, marquardt=True)
        coarse = np.asarray(sol.estimates["back"]["v"])
        g.nodes["back"].value = {"v": coarse.tolist()}
        fine = parts.directions(48)
        for i, (R, c) in enumerate(cams):
            pix = _picture(BACK, R, c, n=20000, seed=i)
            tip = pix[(pix @ fine.T).argmax(axis=0)]
            g.add_factor(G.Factor(f"outline{i}", "part_outline", ["back", f"cam{i}"], {"points": tip.tolist()},
                                  0.5, "test", K=K, kind="uncalibrated", kernel="huber"))
        sol = G.solve(g, marquardt=True)
        got = np.asarray(sol.estimates["back"]["v"])

        rng = np.random.default_rng(5)                           # the true skin above the ground
        P, r = parts.balls(BACK)
        u = rng.normal(size=(len(P), 300, 3))
        x = (P[:, None, :] + r[:, None, None] * u / np.linalg.norm(u, axis=2, keepdims=True)).reshape(-1, 3)
        x = x[(x[:, 2] > 0.3) & (np.abs(parts.surface_gap(BACK, x)) < 1e-6)]
        self.assertGreater(len(x), 300)
        self.assertGreater(np.abs(parts.surface_gap(start, x)).max(), 1.5, "the start is off")
        self.assertLess(np.abs(parts.surface_gap(got, x)).max(), 0.3)
        self.assertEqual(sol.families["part_prior"]["kind"], "regulariser")
        self.assertEqual(sol.families["part_outline"]["outsideGate"], 0)

    def test_a_standing_object_of_known_shape_gives_the_camera_and_a_linear_statement_its_height(self):
        box = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-0.5, 0.5) for z in (0.0, 8.0)])    # 8 m tall
        pose = np.array([40.0, -20.0, 25.0, 6.0])                # x, y, yaw (degrees), height: three quarters size
        self.assertAlmostEqual(parts.place(pose, box, 8.0)[:, 2].max(), 6.0)
        dirs = parts.directions(16)
        views = [_camera(az, dist, h, target=(40.0, -20.0, 3.0)) for az, dist, h in ((10, 40, 1.7), (100, 50, 20.0),
                                                                                    (-120, 45, 1.7))]
        g = G.Graph()
        g.add_node(G.Node("box", "ground_pose", [], {"v": [39.4, -19.6, 22.0, 6.4]}))
        g.add_factor(G.Factor("tall", "linear", ["box"], {"A": [[0, 0, 0, 1]], "b": [6.0]}, 0.05, "data sheet"))
        for i, (R, c) in enumerate(views):
            q = (parts.place(pose, box, 8.0) - c) @ R
            pix = q[:, :2] / q[:, 2:] * [K[0][0], K[1][1]] + [K[0][2], K[1][2]]
            R0, c0 = (R, c) if i == 0 else lm.retract("pose", (R, c), np.array([.004, -.003, .002, 1.5, -1.0, 0.5]))
            g.add_node(G.Node(f"cam{i}", "camera_pose", [], {"R": R0.tolist(), "c": c0.tolist()}))
            g.add_factor(G.Factor(f"box@{i}", "object_support", ["box", f"cam{i}"],
                                  {"template": box.tolist(), "height": 8.0, "dirs": dirs.tolist(),
                                   "reach": parts.observed_support(pix, dirs).tolist()}, 0.5, "test", K=K))
        R, c = views[0]
        g.add_factor(G.Factor("hold", "gauge_prior", ["cam0"], {"R": R.tolist(), "c": c.tolist()},
                              [1e-5] * 3 + [1e-3] * 3, "test"))
        sol = G.solve(g, marquardt=True)
        np.testing.assert_allclose(sol.estimates["box"]["v"], pose, atol=0.05)
        for i, (R, c) in enumerate(views):
            # one small object holds a camera's direction well and its distance weakly
            self.assertLess(np.linalg.norm(np.asarray(sol.estimates[f"cam{i}"]["c"]) - c), 1.0, f"camera {i}")
        self.assertEqual(sol.families["linear"]["kind"], "measurement")

    def test_which_blob_is_which_part_is_found_with_the_camera_refitted(self):
        body = [BACK + np.r_[-45.0, 0, 0, -45.0, 0, 0, -45.0, 0, 0, -1.5, -2.5], BACK, NECK + np.r_[[38.0, 0, 0] * 3, 0, 0]]
        R, c = _camera(-80, 260, 1.7, target=(15.0, 0.0, 4.0))
        blobs = [_picture(p, R, c, n=4000, seed=k) for k, p in enumerate(body)]
        self.assertEqual(len(list(parts._orderings(3, 3))), 17)
        R0, c0 = lm.retract("pose", (R, c), np.array([.01, -.008, .004, 4.0, -3.0, 1.0]))     # a camera 5 m off
        ranked = parts.assign(body, R0, c0, K, [blobs[2], blobs[0], blobs[1]])               # blobs in any order
        self.assertEqual(ranked[0]["owners"], [2, 0, 1])
        self.assertLess(ranked[0]["rmsPx"], 1.0)
        self.assertGreater(ranked[1]["rmsPx"], 4 * ranked[0]["rmsPx"], "the right one stands clear of the rest")
        # a part seen in two pieces: both pieces are the one part
        left = blobs[1][blobs[1][:, 0] < np.median(blobs[1][:, 0]) - 3]
        right = blobs[1][blobs[1][:, 0] > np.median(blobs[1][:, 0]) + 3]
        ranked = parts.assign(body, R0, c0, K, [blobs[0], left, right, blobs[2]])
        self.assertEqual(ranked[0]["owners"], [0, 1, 1, 2])

    def test_a_part_is_a_closed_lite_step_mesh_on_the_ground(self):
        V, F = parts.solid(NECK)
        self.assertGreaterEqual(V[:, 2].min(), -1e-6, "nothing under the ground")
        self.assertLess(np.abs(parts.surface_gap(NECK, V[V[:, 2] > 0.01])).max(), 0.04, "its skin is the balls'")
        edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        self.assertTrue(np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2), "closed: two faces an edge")
        m = parts.lite_step_mesh(NECK)
        self.assertEqual(len(m.vertices), len(V))
        self.assertTrue(m.is_watertight)


if __name__ == "__main__":
    unittest.main()
