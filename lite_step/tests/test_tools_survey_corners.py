"""The corner tool (spec "Pixel evidence by source", B1): a corner as the crossing of two fitted edge lines, on
synthetic pictures whose corners the test knows, and the cases it must refuse."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from tools.factorgraph import graph as G
from tools.factorgraph import observed, se3
from tools.survey import corners as C

SCALE = 8


def picture(polys, size=(400, 300), body=(40, 45, 50), sky=(200, 170, 150), noise=0.0, seed=0):
    """A dark body (one or more polygons) on a bright background, anti-aliased: drawn ``SCALE`` times finer and
    averaged down, so an edge at pixel ``p`` lies at ``p`` (pixel centres at integers)."""
    w, h = size
    big = np.empty((h * SCALE, w * SCALE, 3), np.uint8)
    big[:] = sky
    for p in polys:
        cv2.fillPoly(big, [np.round((np.asarray(p, float) + 0.5) * SCALE - 0.5).astype(np.int32)], body)
    img = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float64)
    if noise:
        img += np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def trace_of(poly, rng, sd=2.0, names=None):
    """A rough trace of a closed polygon: a stretch per side, a corner feature per vertex, all off by ``sd``."""
    poly = np.asarray(poly, float)
    n = len(poly)
    ends = poly + rng.normal(0, sd, poly.shape)
    names = names or [f"c{i}" for i in range(n)]
    return {"version": "2.0", "photo": "photo-01",
            "parts": [{"owner": "box", "closed": True,
                       "stretches": [{"id": f"s{i}", "kind": "sky", "points": [ends[i].tolist(), ends[(i + 1) % n].tolist()]}
                                     for i in range(n)]}],
            "features": [{"id": names[i], "kind": "corner", "px": (poly[i] + rng.normal(0, sd, 2)).tolist(),
                          "edges": [f"s{(i - 1) % n}", f"s{i}"]} for i in range(n)]}


QUAD = [[80.3, 60.7], [310.6, 82.2], [295.1, 240.4], [95.8, 225.9]]


class OnAKnownPicture(unittest.TestCase):
    def test_every_corner_of_a_clean_quadrilateral_is_found_within_a_tenth_of_a_pixel(self):
        img = picture([QUAD])
        res = C.measure(img, trace_of(QUAD, np.random.default_rng(1)))
        self.assertEqual(res["refused"], [])
        got = np.array([c["px"] for c in res["corners"]])
        self.assertLess(float(np.abs(got - QUAD).max()), 0.1)

    def test_with_pixel_noise_the_error_stays_within_the_tools_own_sigma(self):
        img = picture([QUAD], noise=6.0, seed=3)
        res = C.measure(img, trace_of(QUAD, np.random.default_rng(2)))
        got = np.array([c["px"] for c in res["corners"]])
        cov = np.asarray(res["covariance"])
        for j, (g, t) in enumerate(zip(got, QUAD)):
            e = g - t
            self.assertLess(float(np.linalg.norm(e)), 0.3)
            whitened = np.linalg.solve(np.linalg.cholesky(cov[2 * j:2 * j + 2, 2 * j:2 * j + 2]), e)
            self.assertLess(float(np.linalg.norm(whitened)), 4.0)

    def test_corners_that_share_an_edge_share_its_error_and_others_do_not(self):
        res = C.measure(picture([QUAD], noise=4.0), trace_of(QUAD, np.random.default_rng(4)))
        cov = np.asarray(res["covariance"])
        self.assertEqual(cov.shape, (8, 8))
        # c0 and c1 share s0; c0 and c2 share no edge
        self.assertGreater(float(np.abs(cov[0:2, 2:4]).max()), 1e-6)
        self.assertLess(float(np.abs(cov[0:2, 4:6]).max()), 1e-12)
        np.testing.assert_allclose(cov, cov.T, atol=1e-12)
        self.assertTrue(np.all(np.linalg.eigvalsh(cov) > 0))

    def test_a_body_over_its_own_shadow_takes_the_edge_the_trace_is_on(self):
        """The body's bottom edge and the shadow's far edge 8 px below it have the same polarity; the shadow's is
        the stronger. The corner is where the trace is, not where the strongest edge is."""
        quad = [[100.0, 60.0], [300.0, 60.0], [300.0, 200.0], [100.0, 200.0]]
        shadow = [[100.0, 200.0], [330.0, 200.0], [330.0, 208.0], [100.0, 208.0]]
        w, h = 400, 300
        big = np.empty((h * SCALE, w * SCALE, 3), np.uint8)
        big[:] = (230, 230, 230)
        for p, col in ((shadow, (120, 120, 120)), (quad, (70, 70, 70))):
            cv2.fillPoly(big, [np.round((np.asarray(p) + 0.5) * SCALE - 0.5).astype(np.int32)], col)
        img = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
        res = C.measure(img, trace_of(quad, np.random.default_rng(5), sd=1.5))
        got = {c["id"]: c["px"] for c in res["corners"]}
        self.assertLess(float(np.linalg.norm(np.subtract(got["c2"], quad[2]))), 0.6)    # the shadow edge is 8 px off
        self.assertLess(float(np.linalg.norm(np.subtract(got["c3"], quad[3]))), 0.6)


class Refused(unittest.TestCase):
    def test_a_corner_whose_edges_are_nearly_parallel_is_refused_and_says_why(self):
        flat = [[60.0, 100.0], [200.0, 110.0], [340.0, 100.0], [340.0, 220.0], [60.0, 220.0]]   # 8 degrees at [1]
        res = C.measure(picture([flat]), trace_of(flat, np.random.default_rng(6), sd=1.0))
        why = {r["id"]: r["why"] for r in res["refused"]}
        self.assertIn("c1", why)
        self.assertIn("nearly parallel", why["c1"])
        self.assertNotIn("c1", res["order"])

    def test_an_edge_too_short_to_hold_a_line_is_refused(self):
        notch = [[60.0, 60.0], [300.0, 60.0], [300.0, 200.0], [312.0, 212.0], [60.0, 212.0]]
        res = C.measure(picture([notch]), trace_of(notch, np.random.default_rng(7), sd=0.5))
        why = {r["id"]: r["why"] for r in res["refused"]}
        self.assertIn("px", why.get("c2", "") + why.get("c3", ""))

    def test_an_edge_with_nothing_in_its_strip_is_refused_not_guessed(self):
        """The trace says there is an edge where the photo has none (it is 15 px away): no corner is invented."""
        tr = trace_of(QUAD, np.random.default_rng(8), sd=0.5)
        tr["parts"][0]["stretches"][1]["points"] = [[QUAD[1][0] + 15, QUAD[1][1]], [QUAD[2][0] + 15, QUAD[2][1]]]
        res = C.measure(picture([QUAD]), tr)
        refused = {r["id"] for r in res["refused"]}
        self.assertTrue({"c1", "c2"} <= refused, res["refused"])


class IntoTheGraph(unittest.TestCase):
    K = [[900.0, 0.0, 200.0], [0.0, 900.0, 150.0], [0.0, 0.0, 1.0]]

    def _scene(self):
        R = se3.look_at([0.0, -20.0, 2.0], [0.0, 0.0, 2.0])
        c = np.array([0.0, -20.0, 2.0])
        X = {"a": [-3.0, 0.0, 0.0], "b": [3.0, 0.0, 0.0], "c": [3.0, 0.0, 4.0], "d": [-3.0, 0.0, 4.0]}
        px = {k: G.project(self.K, R, c, v)[0] for k, v in X.items()}
        return R, c, X, px

    def test_the_photos_corners_are_one_group_whitened_by_their_joint_covariance(self):
        R, c, X, px = self._scene()
        measured = {"photo": "photo-01", "order": ["a", "b"], "refused": [],
                    "corners": [{"id": "a", "px": (px["a"] + [0.3, 0.0]).tolist()}, {"id": "b", "px": px["b"].tolist()}],
                    "covariance": [[0.04, 0.0, 0.02, 0.0], [0.0, 0.04, 0.0, 0.0], [0.02, 0.0, 0.04, 0.0],
                                   [0.0, 0.0, 0.0, 0.04]]}
        g = G.Graph()
        g.add_node(G.Node("cam", "camera_pose", [], {"R": R.tolist(), "c": c.tolist()}))
        for k in "ab":
            g.add_node(G.Node(k, "tie_point", [], {"p": X[k]}))
        out = C.add(g, measured, camera="cam", points={"a": "a", "b": "b"}, K=self.K, trace_file="traces/photo-01.json")
        f = g.factors[0]
        self.assertEqual((f.type, out["group"]["rows"]), ("corner_group", 4))
        self.assertEqual(f.derived_from, ["traces/photo-01.json", "a", "b"])
        rows = G.residual_rows(g, {n: G.node_value(v) for n, v in g.nodes.items()})
        self.assertEqual(len(rows[0]["groups"]), 1)
        Cv = np.asarray(f.measurement["covariance"])
        e = np.array([-0.3, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(rows[0]["chi2"], e @ np.linalg.solve(Cv, e), rtol=1e-6)

    def test_its_jacobians_match_central_differences(self):
        from tools.factorgraph import lm
        R, c, X, px = self._scene()
        C.register()
        f = G.Factor("g", "corner_group", ["cam", "a", "b"],
                     {"px": [px["a"].tolist(), px["b"].tolist()], "covariance": (np.eye(4) * 0.1 + 0.02).tolist()},
                     1.0, "test", K=self.K)
        fn = G.factor_fn(f)
        vals = [(R, c), np.array(X["a"]) + 0.1, np.array(X["b"]) - 0.05]
        _, J = fn(vals, True)
        for i, kind in enumerate(("pose", "vec", "vec")):
            n = 6 if kind == "pose" else 3
            for k in range(n):
                d = np.zeros(n)
                d[k] = 1e-6
                hi = list(vals)
                lo = list(vals)
                hi[i] = lm.retract(kind, vals[i], d)
                lo[i] = lm.retract(kind, vals[i], -d)
                num = (fn(hi, False)[0] - fn(lo, False)[0]) / 2e-6
                np.testing.assert_allclose(J[i][:, k], num, atol=1e-4)

    def test_a_refused_corner_enters_as_its_typed_hint_with_the_agents_point_sigma(self):
        R, c, X, px = self._scene()
        measured = {"photo": "photo-01", "order": [], "corners": [], "covariance": [],
                    "refused": [{"id": "d", "why": "nearly parallel", "hint": px["d"].tolist(), "source": "agent"}]}
        g = G.Graph()
        g.add_node(G.Node("cam", "camera_pose", [], {"R": R.tolist(), "c": c.tolist()}))
        g.add_node(G.Node("d", "tie_point", [], {"p": X["d"]}))
        out = C.add(g, measured, camera="cam", points={"d": "d"}, K=self.K, trace_file="traces/photo-01.json")
        self.assertIsNone(out["group"])
        self.assertEqual([(f.type, f.kind) for f in g.factors], [("reprojection", "uncalibrated")])
        self.assertGreater(g.factors[0].sigma, 2.0)

    def test_observed_takes_a_group_of_corners(self):
        R, c, X, px = self._scene()
        X2 = {**X, "e": [0.0, 1.0, 5.0]}
        K = self.K
        doc = {"photos": [{"id": "photo-01", "K": K}],
               "points": {k: {"p": v} for k, v in X2.items()},
               "groups": [{"photo": "photo-01", "points": list(X2),
                           "px": [G.project(K, R, c, v)[0].tolist() for v in X2.values()],
                           "covariance": (np.eye(10) * 0.01).tolist()}]}
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "observations.json"
            p.write_text(json.dumps(doc), encoding="utf-8")
            g, report = observed.build(observed.load(p), log=lambda *a: None)
        self.assertEqual(report["photosPlaced"], 1)
        self.assertEqual([f.type for f in g.factors if f.type == "corner_group"], ["corner_group"])


class Calibration(unittest.TestCase):
    def test_the_shipped_calibration_is_for_this_method_from_seeds_0_to_2(self):
        cal = C.calibration()
        self.assertIsNotNone(cal)
        self.assertEqual(cal["method"], C.METHOD)
        self.assertTrue(all("-s0-" in f or "-s1-" in f or "-s2-" in f for f in cal["from"]))
        for k in ("biasPx", "sigmaPx", "outlierShare", "covarianceScale"):
            self.assertIn(k, cal)
        self.assertLessEqual(cal["rmsPx"], 0.3)


if __name__ == "__main__":
    unittest.main()
