"""The open registry, factor kinds, block factors gated per group, covariance from evidence alone and the
station factor (tools/factorgraph/graph.py, lm.py)."""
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


_SAVED = {}


def setUpModule():
    """The types these tests register are theirs alone: the registry is put back afterwards, so a test run later in
    the same process (the contract's type list) sees only the tools' types."""
    if HAVE:
        _SAVED.update(DOF=dict(G.DOF), NODE_TYPES=G.NODE_TYPES, SCALAR_NODES=G.SCALAR_NODES, STEPS=dict(G.STEPS),
                      FACTOR_TYPES=G.FACTOR_TYPES, _FACTOR_REG=dict(G._FACTOR_REG))


def tearDownModule():
    for name, v in _SAVED.items():
        cur = getattr(G, name)
        if isinstance(cur, dict):
            cur.clear()
            cur.update(v)
        else:
            setattr(G, name, v)


def _line_factor_type():
    """A block factor for the tests: rows y_i - (a + b x_i) over a 2-number node, one group per sample."""
    def build(f):
        x = np.asarray(f.measurement["x"], float)
        y = np.asarray(f.measurement["y"], float)

        def fn(vals, with_jac):
            a, b = vals[0]
            return (a + b * x) - y, ([np.c_[np.ones_like(x), x]] if with_jac else None)
        return fn
    G.register_node_type("line", 2)
    G.register_factor_type("line_samples", build, lambda f: len(f.measurement["x"]),
                           groups=lambda f: np.arange(len(f.measurement["x"])))


@unittest.skipUnless(HAVE, "needs scipy")
class Registry(unittest.TestCase):
    def test_a_tool_registers_a_node_and_a_block_factor_and_one_bad_row_fails_only_its_own_gate(self):
        _line_factor_type()
        rng = np.random.default_rng(3)
        x = np.linspace(0, 10, 60)
        y = 1.5 + 0.25 * x + np.clip(rng.normal(0, 0.02, 60), -0.04, 0.04)   # no sample of its own past 2 sigmas
        y[17] += 1.0                                            # one bad sample, 50 sigmas
        g = G.Graph()
        g.add_node(G.Node("l", "line", [], {"v": [0.0, 0.0]}))
        g.add_factor(G.Factor("samples", "line_samples", ["l"], {"x": x.tolist(), "y": y.tolist()}, 0.02, "test",
                              kernel="huber", derived_from=["trace-1"]))
        sol = G.solve(g)
        a, b = sol.estimates["l"]["v"]
        self.assertAlmostEqual(a, 1.5, delta=0.02)
        self.assertAlmostEqual(b, 0.25, delta=0.004)
        row = sol.residuals[0]
        self.assertEqual(row["outsideGate"], 1, "only the bad sample is outside its gate")
        self.assertEqual([k["group"] for k in row["groups"] if not k["inlier"]], [17])
        self.assertEqual(row["derivedFrom"], ["trace-1"])
        self.assertEqual(sol.families["line_samples"]["rows"], 60)
        self.assertEqual(sol.to_json()["families"]["line_samples"]["outsideGate"], 1)

    def test_a_group_shares_one_weight_and_one_gate(self):
        f = lm.Factor([0], lambda vals, wj: (vals[0], [np.eye(4)] if wj else None), 1.0, 1.345,
                      groups=np.array([0, 0, 1, 1]))
        r, Js, loss = lm._whitened(f, [np.array([0.1, 0.1, 30.0, 40.0])], True)
        np.testing.assert_allclose(r[:2], [0.1, 0.1])           # the good group is untouched
        w = np.sqrt(1.345 / 50.0)                                # the bad group's norm is 50
        np.testing.assert_allclose(r[2:], [30.0 * w, 40.0 * w])
        np.testing.assert_allclose(np.diag(Js[0]), [1, 1, w, w])
        self.assertAlmostEqual(loss, 0.5 * 0.02 + 1.345 * 50 - 0.5 * 1.345 ** 2)

    def test_registering_differently_or_over_a_built_in_is_refused_and_any_dof_has_its_gate(self):
        G.register_node_type("offset_px", 1)
        G.register_node_type("offset_px", 1)                    # the same again is fine
        with self.assertRaises(ValueError):
            G.register_node_type("offset_px", 2)
        with self.assertRaises(ValueError):
            G.register_factor_type("reprojection", lambda f: None, 2)
        self.assertAlmostEqual(G.CHI2_99[5], 15.0863, places=3)
        self.assertEqual(G.CHI2_99[2], 9.210)


@unittest.skipUnless(HAVE, "needs scipy")
class Kinds(unittest.TestCase):
    def _graph(self, with_evidence_on_b: bool):
        _line_factor_type()
        g = G.Graph()
        g.add_node(G.Node("l", "line", [], {"v": [0.0, 0.0]}))
        # every sample at x = 0: the evidence holds a, and says nothing of the slope b
        xs = [0.0, 0.0, 0.0] + ([4.0] if with_evidence_on_b else [])
        ys = [1.0, 1.02, 0.98] + ([2.0] if with_evidence_on_b else [])
        g.add_factor(G.Factor("samples", "line_samples", ["l"], {"x": xs, "y": ys}, 0.02, "test"))
        g.add_factor(G.Factor("smooth", "line_samples", ["l"], {"x": [1.0, 2.0], "y": [1.0, 1.0]}, 5.0, "modeller",
                              kind="regulariser"))
        return g

    def test_what_only_a_regulariser_holds_is_not_determined_and_gets_no_covariance(self):
        sol = G.solve(self._graph(False))
        self.assertTrue(sol.converged)
        self.assertEqual(sol.settings["notDetermined"], ["l"])
        self.assertEqual(sol.covariance, {})
        self.assertIn("regularisers are not counted", sol.settings["covarianceWhyNot"])

    def test_the_covariance_is_the_evidences_alone(self):
        sol = G.solve(self._graph(True))
        self.assertNotIn("notDetermined", sol.settings)
        # a's sigma from four samples of 0.02 (three at x = 0 dominate): the regulariser tightens nothing
        with_reg = np.sqrt(sol.covariance["l"][0, 0])
        g2 = self._graph(True)
        g2.factors = g2.factors[:1]
        alone = np.sqrt(G.solve(g2).covariance["l"][0, 0])
        self.assertAlmostEqual(with_reg, alone, delta=1e-4 * alone)
        self.assertEqual(sol.families["line_samples"]["factors"], 2)

    def test_a_sigma_or_a_kind_changed_is_another_evidence_set(self):
        a, b, c = self._graph(True), self._graph(True), self._graph(True)
        b.factors[0].sigma = 0.03
        c.factors[0].kind = "uncalibrated"
        self.assertNotEqual(a.evidence_hash(), b.evidence_hash())
        self.assertNotEqual(a.evidence_hash(), c.evidence_hash())
        with self.assertRaises(ValueError):
            G.Factor("x", "line_samples", ["l"], {"x": [0.0], "y": [0.0]}, 1.0, "t", kind="guess")

    def test_the_variance_factor_is_near_one_when_the_sigma_is_the_noise(self):
        _line_factor_type()
        rng = np.random.default_rng(11)
        x = np.linspace(0, 10, 400)
        y = 2.0 - 0.1 * x + rng.normal(0, 0.05, 400)
        for sigma, lo, hi in ((0.05, 0.8, 1.2), (0.025, 3.2, 4.8)):
            g = G.Graph()
            g.add_node(G.Node("l", "line", [], {"v": [0.0, 0.0]}))
            g.add_factor(G.Factor("s", "line_samples", ["l"], {"x": x.tolist(), "y": y.tolist()}, sigma, "test"))
            vf = G.solve(g).variance_factor
            self.assertTrue(lo < vf < hi, f"sigma {sigma}: variance factor {vf}")


@unittest.skipUnless(HAVE, "needs scipy")
class Station(unittest.TestCase):
    def test_a_stations_jacobian_is_its_retraction(self):
        R = lm.so3_exp(np.array([0.3, -0.2, 0.5]))
        t = np.array([10.0, -4.0, 1.7])
        fn = G.factor_fn(G.Factor("s", "station", ["c"], [10.1, -4.0, 1.6], 0.02, "rtk"))
        e, (J,) = fn([(R, t)], True)
        np.testing.assert_allclose(e, [-0.1, 0.0, 0.1], atol=1e-12)
        for k in range(6):
            d = np.zeros(6)
            d[k] = 1e-6
            e2, _ = fn([lm.retract("pose", (R, t), d)], False)
            np.testing.assert_allclose((e2 - e) / 1e-6, J[:, k], atol=1e-6)

    def test_a_station_places_a_camera_that_a_loose_prior_left_two_metres_off(self):
        R = np.eye(3)
        g = G.Graph()
        g.add_node(G.Node("cam", "camera_pose", [], {"R": R.tolist(), "c": [2.0, 0.0, 0.0]}))
        g.add_factor(G.Factor("prior", "gauge_prior", ["cam"], {"R": R.tolist(), "c": [2.0, 0.0, 0.0]}, 1.0, "first solve"))
        g.add_factor(G.Factor("rtk", "station", ["cam"], [0.0, 0.0, 0.0], [0.02, 0.02, 0.04], "survey", frame="project"))
        sol = G.solve(g)
        c = sol.estimates["cam"]["c"]
        self.assertLess(float(np.linalg.norm(c)), 0.005)
        row = next(r for r in sol.residuals if r["id"] == "rtk")
        self.assertTrue(row["inlier"])
        self.assertEqual(row["kind"], "measurement")
        self.assertEqual(next(r for r in sol.residuals if r["id"] == "prior")["kind"], "gauge")


@unittest.skipUnless(HAVE, "scipy")
class NumericFactor(unittest.TestCase):
    """``graph.numeric_factor`` (spec "Pixel evidence by source", C4): each node steps by its type."""
    WHEN = "2026-06-21T14:00:00+02:00"

    def _vals(self):
        return [np.array([12.0]), np.array([30.0]), np.array([55.6, 12.5]), np.array([1.0, 2.0, 5.0]),
                np.array([3.0, -1.0, 0.0])]

    def _err(self, v):
        return G.sun_shadow_residual(v[0][0], v[1][0], v[2], v[3], v[4], self.WHEN)

    def test_it_matches_the_built_in_sun_shadow_jacobians_clock_included(self):
        f = G.Factor("s", "sun_shadow", ["h", "c", "g", "p", "q"], {"when": self.WHEN}, 0.01, "test")
        _, analytic = G.factor_fn(f)(self._vals(), True)
        _, numeric = G.numeric_factor(self._err, ["heading", "clock", "geo", "tie_point", "tie_point"])(self._vals(), True)
        for a, b in zip(analytic, numeric):
            np.testing.assert_allclose(b, a, atol=1e-9)
        self.assertGreater(float(np.abs(numeric[1]).max()), 1e-6)

    def test_a_clock_stepped_like_a_length_gives_no_derivative(self):
        """The failure the step per type removes: 1e-5 s sits at the rounding limit of the day count."""
        _, J = G.numeric_factor(self._err, ["vec"] * 5)(self._vals(), True)
        self.assertLess(float(np.abs(J[1]).max()), 1e-6)

    def test_a_camera_moves_on_its_tangent_and_a_new_type_takes_its_own_step(self):
        G.register_node_type("test_scaled", 1, step=0.5)
        self.assertEqual(G.step_of("test_scaled"), (0.5,))
        self.assertEqual(G.step_of("camera_pose")[:3], (1e-6,) * 3)
        with self.assertRaises(ValueError):
            G.register_node_type("test_scaled", 1, step=0.25)
        R = lm.so3_exp([0.1, -0.2, 0.3])
        t = np.array([1.0, 2.0, 3.0])
        p = np.array([0.5, 0.0, 9.0])
        K = [[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]]
        f = G.Factor("r", "reprojection", ["cam", "p"], [300.0, 200.0], 1.0, "test", K=K)
        _, analytic = G.factor_fn(f)([(R, t), p], True)
        num = G.numeric_factor(lambda v: G.project(K, v[0][0], v[0][1], v[1])[0] - [300.0, 200.0],
                               ["camera_pose", "tie_point"])
        _, J = num([(R, t), p], True)
        np.testing.assert_allclose(J[0], analytic[0], atol=1e-4)
        np.testing.assert_allclose(J[1], analytic[1], atol=1e-6)

    def test_an_array_keeps_its_shape_in_the_saved_graph(self):
        a = np.arange(6.0).reshape(2, 3) / 3
        self.assertEqual(G._plain(a), [[0.0, 0.333333333, 0.666666667], [1.0, 1.333333333, 1.666666667]])
        self.assertEqual(G._plain(np.array([1.0, 2.0])), [1.0, 2.0])
        self.assertEqual(G._plain(np.float64(2.5)), 2.5)


if __name__ == "__main__":
    unittest.main()
