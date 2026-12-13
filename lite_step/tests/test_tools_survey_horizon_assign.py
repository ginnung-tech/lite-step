"""The horizon tool (spec "Pixel evidence by source", B3) and edge points given to parts (B7), on synthetic pictures
and parts whose answer the test knows."""
import unittest

import numpy as np

from tools.factorgraph import graph as G
from tools.factorgraph import se3
from tools.survey import horizon as H
from tools.survey import parts

K = [[1000.0, 0.0, 640.0], [0.0, 1000.0, 480.0], [0.0, 0.0, 1.0]]


def picture(slope, at_left, size=(1280, 960), seed=0, ground=True):
    """A smooth sky (a gentle gradient) over a textured ground whose top edge is the line through (0, at_left)
    with ``slope``; anti-aliased by drawing 8 times finer."""
    w, h = size
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    sky = 150 + 40 * yy / h
    img = np.repeat(sky[..., None], 3, axis=2)
    if ground:
        tex = 170 + 30 * rng.standard_normal((h, w))
        cover = np.zeros((h, w))
        for k in range(8):                     # the share of each pixel below the line, by 8 sub-rows
            cover += (yy - 0.5 + (k + 0.5) / 8 > at_left + slope * xx)
        cover /= 8
        img = img * (1 - cover[..., None]) + tex[..., None] * cover[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


class Horizon(unittest.TestCase):
    def test_a_tilted_ground_edge_is_found_to_a_fraction_of_a_pixel(self):
        res = H.find(picture(0.02, 430.3))
        self.assertIsNotNone(res)
        for u, v in res["ends"]:
            self.assertLess(abs(v - (430.3 + 0.02 * u)), 1.0)
        self.assertAlmostEqual(res["slope"], 0.02, delta=1e-3)

    def test_no_ground_no_horizon(self):
        self.assertIsNone(H.find(picture(0.0, 400.0, ground=False)))

    def test_its_factor_is_zero_on_the_true_horizon_and_off_when_the_camera_tilts(self):
        c = np.array([0.0, -20.0, 1.6])
        R = se3.look_at(c, [0.0, 0.0, 1.6])                 # level: the horizon through the principal point
        found = {"ends": [[76.5, 480.0], [1203.5, 480.0]]}
        g = G.Graph()
        g.add_node(G.Node("cam", "camera_pose", [], {"R": R.tolist(), "c": c.tolist()}))
        f = H.add(g, found, camera="cam", K=K, photo="photo-01", sigma={"offsetSigmaPx": 1.0, "tiltSigmaPx": 1.0},
                  sigma_reason="a test")
        self.assertEqual((f.type, f.kind), ("horizon_line", "uncalibrated"))
        e, _ = G.factor_fn(f)([(R, c)], False)
        np.testing.assert_allclose(e, 0.0, atol=1e-6)
        from tools.factorgraph import lm
        tipped = R @ lm.so3_exp([0.01, 0.0, 0.0])          # pitched 0.01 rad: the horizon moves ~10 px
        e2, _ = G.factor_fn(f)([(tipped, c)], False)
        self.assertGreater(abs(e2[0]), 5.0)
        with self.assertRaisesRegex(ValueError, "reason"):
            H.add(g, found, camera="cam", K=K, photo="photo-02", sigma={"offsetSigmaPx": 1.0, "tiltSigmaPx": 1.0})

    def test_the_shipped_calibration_says_each_ground_from_seeds_0_to_2(self):
        for ground in H.GROUNDS:
            cal = H.calibration(ground)
            self.assertIsNotNone(cal, ground)
            self.assertTrue(all("-s0-" in f or "-s1-" in f or "-s2-" in f for f in cal["from"]))
            for k in ("offsetBiasPx", "offsetSigmaPx", "tiltBiasPx", "tiltSigmaPx", "offsetOutlierShare"):
                self.assertIn(k, cal)
        self.assertGreater(H.calibration("ends")["offsetBiasPx"], 10.0)    # a ground that ends lies below it


class AssignPoints(unittest.TestCase):
    def setUp(self):
        self.c = np.array([0.0, -40.0, 3.0])
        self.R = se3.look_at(self.c, [0.0, 0.0, 3.0])
        self.parts = {"west": parts.sphere([-6.0, 0.0, 1.0], 3.0), "east": parts.sphere([6.0, 0.0, 1.0], 3.0)}

    def _limb(self, centre):
        q = (np.asarray(centre) - self.c) @ self.R
        o = q[:2] / q[2] * 1000.0 + [640.0, 480.0]
        return o + [0.0, -3.0 / 40.0 * 1000.0]                     # the top of the ball, about

    def test_each_point_goes_to_the_nearest_part_and_a_far_one_to_none(self):
        pts = np.array([self._limb([-6.0, 0.0, 1.0]), self._limb([6.0, 0.0, 1.0]), [640.0, 100.0]])
        res = parts.assign_points(self.parts, self.R, self.c, K, pts)
        self.assertEqual(res["owners"], ["west", "east", None])
        self.assertEqual([u["index"] for u in res["unused"]], [2])
        self.assertEqual(res["unused"][0]["why"], "far from every part")
        self.assertGreater(res["unused"][0]["distancePx"], parts.GATE_PX["snapped"])

    def test_the_stretch_owner_overrides_and_the_drawn_gate_is_wider(self):
        p = self._limb([6.0, 0.0, 1.0]) + [0.0, -30.0]                # 30 px above the east ball
        self.assertEqual(parts.assign_points(self.parts, self.R, self.c, K, [p])["owners"], [None])
        self.assertEqual(parts.assign_points(self.parts, self.R, self.c, K, [p], source="drawn")["owners"], ["east"])
        near_east = self._limb([6.0, 0.0, 1.0])
        res = parts.assign_points(self.parts, self.R, self.c, K, [near_east], owner="west", source="drawn")
        self.assertEqual(res["owners"], [None])                         # the owner is far: unused, not moved
        with self.assertRaises(ValueError):
            parts.assign_points(self.parts, self.R, self.c, K, [near_east], owner="north")


if __name__ == "__main__":
    unittest.main()
