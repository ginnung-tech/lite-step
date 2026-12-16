"""The factor graph (tools/factorgraph) and the factor test harness's own measures (tools/factortest).

No Godot here: the solver, initialization, the projection check's corner measure and the evaluator run on
synthetic numbers and pictures. They skip when OpenCV or SciPy is not installed
(tools/factorgraph/requirements.txt). ``AgainstGtsam`` solves the same graphs with GTSAM as well and skips where
GTSAM is not installed (it has no Windows wheel; CI installs it)."""
from __future__ import annotations

import importlib.util
import unittest

import numpy as np

HAVE = all(importlib.util.find_spec(m) for m in ("cv2", "scipy"))
HAVE_GTSAM = HAVE and importlib.util.find_spec("gtsam") is not None


def _board(size=0.25, cols=4, rows=3, gap=0.0625):
    out = {}
    for r in range(rows):
        for c in range(cols):
            x0 = -0.75 + c * (size + gap) - 0.0
            y0 = 0.5 - 0.0625 - r * (size + gap)
            out[r * cols + c] = np.array([[x0, y0, 0], [x0 + size, y0, 0], [x0 + size, y0 - size, 0],
                                          [x0, y0 - size, 0]], float)
    return out


K = np.array([[1029.0, 0, 639.5], [0, 1029.0, 479.5], [0, 0, 1]])


@unittest.skipUnless(HAVE, "needs opencv and scipy")
class Frames(unittest.TestCase):
    def test_a_godot_camera_converts_to_opencv_and_back(self):
        from tools.factorgraph import se3
        R = se3.look_at([3.0, -2.0, 1.6], [0.0, 0.0, 0.0])
        B = se3.R_PROJECT_GODOT.T @ R @ se3.GODOT_CAM_TO_CV
        R2, c2 = se3.godot_camera_to_project(B, se3.project_to_godot([3.0, -2.0, 1.6]))
        np.testing.assert_allclose(R2, R, atol=1e-12)
        np.testing.assert_allclose(c2, [3.0, -2.0, 1.6], atol=1e-12)
        # Godot's camera looks along its -Z: in the project frame that is the OpenCV camera's +z
        np.testing.assert_allclose(se3.R_PROJECT_GODOT @ -B[:, 2], R[:, 2], atol=1e-12)

    def test_look_at_puts_the_target_on_the_principal_point(self):
        from tools.factorgraph import se3
        R = se3.look_at([2.0, 3.0, 1.7], [0.1, -0.2, 0.0])
        uv, z = se3.project_points(K, R, [2.0, 3.0, 1.7], [[0.1, -0.2, 0.0]])
        np.testing.assert_allclose(uv[0], [K[0, 2], K[1, 2]], atol=1e-9)
        self.assertGreater(z[0], 0)
        uv_up, _ = se3.project_points(K, R, [2.0, 3.0, 1.7], [[0.1, -0.2, 0.5]])
        self.assertLess(uv_up[0, 1], K[1, 2], "a point above the target is higher in the picture (smaller v)")

    def test_umeyama_recovers_a_similarity(self):
        from tools.factorgraph import se3
        rng = np.random.default_rng(3)
        X = rng.normal(size=(20, 3))
        R = se3.so3_exp([0.3, -0.2, 1.1])
        Y = 1.7 * X @ R.T + [0.5, -1.0, 2.0]
        s, R2, t = se3.umeyama(X, Y, with_scale=True)
        self.assertAlmostEqual(s, 1.7, places=9)
        np.testing.assert_allclose(R2, R, atol=1e-9)
        np.testing.assert_allclose(t, [0.5, -1.0, 2.0], atol=1e-9)

    def test_k_uses_the_corner_convention(self):
        from tools.factortest import capture
        Kc = capture.intrinsics({"width": 1280, "height": 960, "fovY": 50.0})
        self.assertEqual((Kc[0, 2], Kc[1, 2]), (640.0, 480.0))   # the picture's centre: corner convention
        self.assertAlmostEqual(Kc[1, 1], 480 / np.tan(np.radians(25)), places=9)


def _graph(rng, *, control: bool, gauge: bool = True, outlier: bool = False, pixel_sigma=0.5):
    from tools.factorgraph import graph as G, se3
    pts = {f"m{m}c{k}": p for m, cs in _board().items() for k, p in enumerate(cs)}
    cams = {}
    for i, a in enumerate(np.linspace(0, 2 * np.pi, 9)[:-1]):
        c = np.array([3 * np.cos(a), 3 * np.sin(a), 1.6])
        cams[f"cam{i}"] = (se3.look_at(c, [0, 0, 0]), c)
    g = G.Graph()
    for k, (R, c) in cams.items():
        g.add_node(G.Node(k, "camera_pose", [k], {"R": se3.so3_exp(rng.normal(0, 0.01, 3)) @ R,
                                                   "c": c + rng.normal(0, 0.03, 3)}))
    for k, p in pts.items():
        g.add_node(G.Node(k, "marker_point", [], {"p": p + rng.normal(0, 0.01, 3)}))
    for ck, (R, c) in cams.items():
        uv, _ = se3.project_points(K, R, c, np.stack(list(pts.values())))
        for (pk, _), m in zip(pts.items(), uv):
            meas = m + rng.normal(0, pixel_sigma, 2)
            if outlier and ck == "cam3" and pk == "m5c2":
                meas = m + [25.0, -18.0]
            g.add_factor(G.Factor(f"r/{ck}/{pk}", "reprojection", [ck, pk], meas.tolist(), pixel_sigma, ck,
                                  kernel="huber", K=K.tolist()))
    for m in _board():
        for k in range(4):
            g.add_factor(G.Factor(f"s/{m}/{k}", "marker_size", [f"m{m}c{k}", f"m{m}c{(k + 1) % 4}"], 0.25, 1e-4,
                                  "print"))
    if control:
        for pk in ("m0c0", "m3c1", "m8c3", "m11c2"):
            g.add_factor(G.Factor(f"c/{pk}", "control_prior", [pk], (pts[pk] + rng.normal(0, 0.002, 3)).tolist(),
                                  0.002, "survey"))
    elif gauge:
        R, c = cams["cam0"]
        g.add_factor(G.Factor("gauge", "gauge_prior", ["cam0"], {"R": R.tolist(), "c": c.tolist()}, 1e-6, "gauge"))
    truth = {"cameras": {k: {"R": R, "c": c} for k, (R, c) in cams.items()}, "points": pts}
    return g, truth


@unittest.skipUnless(HAVE, "needs opencv and scipy")
class Solve(unittest.TestCase):
    def test_control_points_give_an_absolute_honest_solve(self):
        from tools.factorgraph import graph as G
        from tools.factortest import evaluate as EV
        runs = []
        for seed in range(8):
            g, truth = _graph(np.random.default_rng(seed), control=True)
            sol = G.solve(g)
            self.assertTrue(sol.settings["gaugeFixed"])
            m = EV.evaluate(sol, truth, absolute=True)
            self.assertLess(m["pointErrorMedianM"], 0.005)
            runs.append(m)
        pooled = EV.pooled_nees(runs)
        # joint NEES per degree of freedom near 1 when the covariances are honest; wide band: 8 runs
        self.assertGreater(pooled["jointPerDof"], 0.4)
        self.assertLess(pooled["jointPerDof"], 2.0)

    def test_a_free_gauge_is_said_not_hidden(self):
        from tools.factorgraph import graph as G
        g, _ = _graph(np.random.default_rng(0), control=False, gauge=False)
        sol = G.solve(g)
        self.assertFalse(sol.settings["gaugeFixed"])
        self.assertIn("singular", sol.settings["covarianceWhyNot"])
        self.assertEqual(sol.covariance, {})

    def test_an_absolute_run_without_covariance_is_reported_not_crashed(self):
        from tools.factorgraph import graph as G
        from tools.factortest import evaluate as EV
        g, truth = _graph(np.random.default_rng(0), control=True)
        sol = G.solve(g)
        sol.covariance.clear()
        sol.settings["covarianceWhyNot"] = "Indeterminate linear system near p55"
        m = EV.evaluate(sol, truth, absolute=True)
        self.assertIsNone(m["nees"])
        self.assertIn("p55", m["neesWhyNot"])
        self.assertLess(m["pointErrorMedianM"], 0.005)

    def test_an_outlier_lands_outside_the_gate_and_the_rest_inside(self):
        from tools.factorgraph import graph as G
        g, _ = _graph(np.random.default_rng(1), control=False, outlier=True)
        sol = G.solve(g)
        bad = {r["id"]: r for r in sol.residuals}["r/cam3/m5c2"]
        self.assertFalse(bad["inlier"])
        inl = [r["inlier"] for r in sol.residuals if r["type"] == "reprojection"]
        self.assertGreater(sum(inl) / len(inl), 0.97)

    def test_a_version_follows_the_evidence(self):
        g1, _ = _graph(np.random.default_rng(2), control=True)
        g2, _ = _graph(np.random.default_rng(2), control=True)
        self.assertEqual(g1.evidence_hash(), g2.evidence_hash())
        g2.factors[0].enabled = False
        self.assertNotEqual(g1.evidence_hash(), g2.evidence_hash())

    def test_photos_only_are_compared_after_a_similarity(self):
        from tools.factorgraph import graph as G
        from tools.factortest import evaluate as EV
        g, truth = _graph(np.random.default_rng(4), control=False)
        m = EV.evaluate(G.solve(g), truth, absolute=False)
        self.assertLess(m["pointErrorMedianM"], 0.005)
        self.assertIsNone(m["nees"])
        self.assertIn("gauge", m["neesWhyNot"])


@unittest.skipUnless(HAVE_GTSAM, "needs gtsam (no Windows wheel; CI installs it)")
class AgainstGtsam(unittest.TestCase):
    """lm.py (NumPy and SciPy) gives what GTSAM gives on the same graphs: the optimum, the cost, every marginal
    covariance, the points' joint covariance and every whitened residual."""

    def _same(self, g):
        from tools.factorgraph import graph as G, gtsam_reference as GR
        ours, ref = G.solve(g), GR.solve(g)
        self.assertEqual(ours.settings["gaugeFixed"], ref.settings["gaugeFixed"])
        self.assertTrue(ours.converged)
        self.assertTrue(ref.converged)
        self.assertAlmostEqual(ours.cost, ref.cost, delta=1e-6 * max(1.0, ref.cost))
        for nid, e in ref.estimates.items():
            for k, v in e.items():
                np.testing.assert_allclose(ours.estimates[nid][k], v, atol=1e-6, err_msg=f"{nid} {k}")
        self.assertEqual(set(ours.covariance), set(ref.covariance))
        for nid, C in ref.covariance.items():
            np.testing.assert_allclose(ours.covariance[nid], C, rtol=1e-3, atol=1e-3 * float(np.abs(C).max()),
                                       err_msg=f"covariance of {nid}")
        if ref.point_joint is not None:
            self.assertEqual(ours.point_ids, ref.point_ids)
            np.testing.assert_allclose(ours.point_joint, ref.point_joint, rtol=1e-3,
                                       atol=1e-3 * float(np.abs(ref.point_joint).max()))
        for a, b in zip(ours.residuals, ref.residuals):
            self.assertEqual(a["id"], b["id"])
            if b.get("enabled"):
                np.testing.assert_allclose(a["whitened"], b["whitened"], atol=1e-3, err_msg=a["id"])  # both stop at 1e-10
        return ours, ref

    def test_isam2_one_photo_at_a_time_ends_where_the_batch_solve_does(self):
        """Spec "iSAM2 against batch": the photos arrive one by one (the first two with every point, so the points
        are seen twice from the start) and iSAM2 updates after each; at the end it agrees with the batch solve. Can
        fail: a factor left out of the steps, or a camera never relinearised, leaves it short of the batch optimum."""
        from tools.factorgraph import graph as G, gtsam_reference as GR
        g, _ = _graph(np.random.default_rng(5), control=True)
        batch = G.solve(g)
        cams = [n for n, node in g.nodes.items() if node.type == "camera_pose"]
        points = [n for n, node in g.nodes.items() if node.type != "camera_pose"]
        values, errors = GR.solve_incremental(g, [cams[:2] + points] + [[c] for c in cams[2:]])
        self.assertEqual(len(errors), len(cams) - 1)
        self.assertAlmostEqual(errors[-1], batch.cost, delta=1e-3 * max(1.0, batch.cost))
        for nid in cams:
            np.testing.assert_allclose(values[nid][1], batch.estimates[nid]["c"], atol=1e-4, err_msg=nid)
        for nid in points:
            np.testing.assert_allclose(values[nid], batch.estimates[nid]["p"], atol=1e-4, err_msg=nid)
        with self.assertRaises(ValueError):
            GR.solve_incremental(g, [cams])

    def test_markers_with_control_points_and_a_huber_kernel(self):
        for seed in range(3):
            g, _ = _graph(np.random.default_rng(seed), control=True)
            self._same(g)

    def test_an_outlier_under_huber_with_a_gauge_prior(self):
        g, _ = _graph(np.random.default_rng(1), control=False, outlier=True)
        ours, _ = self._same(g)
        self.assertFalse({r["id"]: r for r in ours.residuals}["r/cam3/m5c2"]["inlier"])

    def test_the_sun_the_figure_the_place_and_the_time(self):
        from tools.factorgraph import observed as O
        doc, _ = Observed()._doc()
        g, _ = O.build(doc, log=lambda *_: None)
        ours, ref = self._same(g)
        self.assertAlmostEqual(float(ours.estimates["heading"]["v"][0]), float(ref.estimates["heading"]["v"][0]),
                               places=6)

    def test_both_say_when_the_gauge_is_free(self):
        g, _ = _graph(np.random.default_rng(0), control=False, gauge=False)
        from tools.factorgraph import graph as G, gtsam_reference as GR
        self.assertFalse(G.solve(g).settings["gaugeFixed"])
        self.assertFalse(GR.solve(g).settings["gaugeFixed"])


@unittest.skipUnless(HAVE, "needs opencv and scipy")
class Initialization(unittest.TestCase):
    def test_far_grazing_photos_are_placed_without_the_planar_flip(self):
        from tools.factorgraph import model as M, se3
        board = _board()
        dets, Ks, truth = {}, {}, {}
        rng = np.random.default_rng(5)
        for i, a in enumerate(np.linspace(0, 2 * np.pi, 7)[:-1]):
            c = np.array([5.0 * np.cos(a), 5.0 * np.sin(a), 1.5])  # far and low: single markers are ambiguous
            R = se3.look_at(c, [0, 0, 0])
            truth[f"p{i}"] = (R, c)
            Ks[f"p{i}"] = K
            dets[f"p{i}"] = {m: se3.project_points(K, R, c, cs)[0] + rng.normal(0, 0.3, (4, 2))
                             for m, cs in board.items()}
        cams, markers, rep = M.initialize(dets, Ks, 0.25)
        self.assertEqual(len(cams), 6)
        self.assertLess(rep["initReprojRmsPx"]["max"], 2.0)
        # the initialization frame is a marker's: compare relative camera distances, which do not depend on it
        est = np.array([cams[f"p{i}"][1] for i in range(6)])
        tru = np.array([truth[f"p{i}"][1] for i in range(6)])
        de = np.linalg.norm(est[:, None] - est[None], axis=2)
        dt = np.linalg.norm(tru[:, None] - tru[None], axis=2)
        self.assertLess(np.max(np.abs(de - dt)), 0.25)


@unittest.skipUnless(HAVE, "needs opencv and scipy")
class ProjectionCheck(unittest.TestCase):
    def test_a_blurred_square_is_measured_where_it_is_in_linear_light(self):
        """A dark square drawn at 8x, averaged down in linear light and stored as sRGB (as a renderer does):
        the corner measure finds the true corners to within a quarter pixel; on the sRGB values it misses by half one."""
        import cv2
        from tools.factortest import projection as PC
        S = 8
        W = H = 200
        true = np.array([[70.3, 68.6], [132.1, 73.4], [128.7, 135.2], [67.9, 130.8]])
        hi = np.ones((H * S, W * S), np.float64)
        cv2.fillPoly(hi, [np.round(true * S - 0.5).astype(np.int32)], 0.02)   # corner-convention truth on the fine grid
        lin = hi.reshape(H, S, W, S).mean(axis=(1, 3))
        lin = cv2.GaussianBlur(lin, (0, 0), 0.6)
        srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
        gray = np.clip(np.round(srgb * 255), 0, 255).astype(np.uint8)
        guess = true + np.array([[0.6, 0.5], [-0.6, 0.5], [-0.5, -0.6], [0.5, -0.6]])  # biased inward
        got = PC.refine_quad(PC.srgb_to_linear(gray), guess, bits=1, min_bit_px=4.0)
        self.assertIsNotNone(got)
        # 0.15 px here; the same measure on the sRGB values misses by 0.5 px
        self.assertLess(np.max(np.linalg.norm(got - true, axis=1)), 0.25)

    def test_the_print_carries_the_size_error_the_evidence_states(self):
        from tools.factortest import scene
        spec = scene.load("L0")
        b = spec["board"]
        sizes = np.array([b["markerSize"] * scene.print_scale(spec, s) for s in range(400)])
        self.assertAlmostEqual(float(np.std(sizes)), b["sizeSigma"], delta=0.15 * b["sizeSigma"])
        self.assertAlmostEqual(float(np.mean(sizes)), b["markerSize"], delta=0.2 * b["sizeSigma"])
        c = scene.marker_corners(b, 1.01)[0]
        self.assertAlmostEqual(float(np.linalg.norm(c[1] - c[0])), b["markerSize"] * 1.01, places=12)

    def test_the_l0_board_looks_different_flipped_or_turned(self):
        from tools.factortest import scene
        b = scene.load("L0")["board"]
        centres = {m: c.mean(0)[:2] for m, c in scene.marker_corners(b).items()}
        self.assertEqual(len(centres), 9)
        P = np.array(sorted(map(tuple, np.round(list(centres.values()), 6))))
        for M in (np.diag([-1, 1]), np.diag([1, -1]), np.diag([-1, -1])):  # mirror x, mirror y, half turn
            Q = np.array(sorted(map(tuple, np.round(P @ M.T, 6))))
            self.assertFalse(np.allclose(P, Q), f"the layout maps onto itself under {M.tolist()}")

    def test_a_board_picture_must_be_a_power_of_two(self):
        import tempfile
        from pathlib import Path
        from tools.factortest import scene
        b = {"dictionary": "DICT_4X4_50", "cols": 4, "rows": 3, "markerSize": 0.25, "gap": 0.0625,
             "marginX": 0.40625, "marginY": 0.0625, "pxPerMetre": 1024, "removed": [2, 7, 9],
             "offsets": {"10": [-0.0625, 0.0]}}
        with tempfile.TemporaryDirectory() as d:
            scene.board_image(b, Path(d) / "ok.png")
            with self.assertRaises(ValueError):
                scene.board_image({**b, "pxPerMetre": 1000}, Path(d) / "bad.png")


@unittest.skipUnless(HAVE, "needs opencv and scipy")
class Plots(unittest.TestCase):
    def test_tukey_whiskers_stop_at_one_and_a_half_iqr_and_the_rest_are_outliers(self):
        from tools.factorgraph import plots
        s = plots.tukey([1, 2, 3, 4, 5, 6, 7, 8, 9, 30])
        self.assertEqual((s["q1"], s["median"], s["q3"]), (3.25, 5.5, 7.75))
        self.assertEqual(s["high"], 9.0)        # 7.75 + 1.5 * 4.5 = 14.5: 30 is beyond
        self.assertEqual(s["outliers"], [30.0])
        self.assertIsNone(plots.tukey([None, float("nan")]))

    def test_a_box_plot_is_a_picture_of_the_asked_size(self):
        from tools.factorgraph import plots
        img = plots.box_plot([("a", [0.1, 0.2, 0.3]), ("b", [])], title="t", unit="px", limit=0.25,
                             limit_label="gate", size=(300, 200))
        self.assertEqual(img.shape, (200, 300, 3))

    def test_the_largest_residuals_of_a_photo_are_traced_from_its_box_plot_to_their_corners_in_3d(self):
        from tools.factorgraph import review
        errs = [0.05, 0.4, 0.1, 0.38, 0.12, 0.39, 0.37, 0.08]
        items = [{"point": f"m{i}c0", "px": [10.0 * i, 20.0 * i], "world": [float(i), 1.0, 2.0], "err": e}
                 for i, e in enumerate(errs)]
        notes = review._box_plot_on_screen(items, 0.2)
        anchors = [n[k] for n in notes for k in ("at", "from", "to") if k in n]
        self.assertFalse(any("px" in a for a in anchors), "no 2D photo points: figures on the screen, marks in 3D")
        self.assertTrue(all(0 <= v <= 1 for a in anchors if "screen" in a for v in a["screen"]))
        traced = [n for n in notes if n["kind"] == "line" and "world" in n["to"]]
        self.assertEqual([n["to"]["world"] for n in traced], [[1.0, 1.0, 2.0], [5.0, 1.0, 2.0], [3.0, 1.0, 2.0],
                                                             [6.0, 1.0, 2.0]])
        self.assertTrue(all("screen" in n["from"] for n in traced), "each leader starts at the box plot")
        labels = [n for n in notes if n["kind"] == "callout" and n["text"].startswith("m")]
        self.assertEqual([n["text"] for n in labels], ["m1c0 0.40", "m5c0 0.39", "m3c0 0.38", "m6c0 0.37"])
        ys = [n["at"]["screen"][1] for n in labels]
        self.assertTrue(all(b - a >= 0.035 - 1e-6 for a, b in zip(ys, ys[1:])), ys)
        self.assertTrue(any(n["kind"] == "callout" and n["text"] == "99% gate 0.20" for n in notes))
        three = review._box_plot_on_screen(items[:3], None)
        self.assertEqual(sum(1 for n in three if n["kind"] == "circle" and "screen" in n["at"]), 3)
        self.assertEqual([n["kind"] for n in review._box_plot_on_screen([], 0.2)], ["callout"])

    def test_the_figures_texts_stay_on_the_picture_and_never_overlap(self):
        from tools.factorgraph import review
        cases = [([0.05, 0.4, 0.1, 0.38, 0.12, 0.39, 0.37, 0.08, 2.5], None, "m{}c0"),
                 ([0.3, 0.31, 0.32, 0.33, 0.34, 0.35], 0.34, "tower-north-east-top-{}"),
                 ([5.0, 4.9, 4.8, 4.7, 0.1], 4.95, "p{}"),
                 ([1.0, 1.0, 1.0, 1.0, 1.0], 0.01, "edge-point-{}")]
        for errs, gate, name in cases:
            items = [{"point": name.format(i), "world": [float(i), 1.0, 2.0], "err": e} for i, e in enumerate(errs)]
            notes, _ = review.residual_figure(items, gate, what="edge point")
            boxes = [review.callout_box(n["text"], *n["at"]["screen"]) for n in notes if n["kind"] == "callout"]
            for b in boxes:
                self.assertTrue(0.0 <= b[0] and b[2] <= 1.0 and 0.0 <= b[1] and b[3] <= 1.0, (name, b))
            for i, a in enumerate(boxes):
                for b in boxes[i + 1:]:
                    apart = a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]
                    self.assertTrue(apart, (name, a, b))

    def test_only_a_point_beyond_the_gate_or_the_needle_is_drawn_in_the_warning_colour(self):
        from tools.factorgraph import review
        errs = [0.30, 0.31, 0.32, 0.33, 0.29, 0.30, 0.31, 0.9]
        items = [{"point": f"p{i}", "world": [float(i), 1.0, 2.0], "err": e} for i, e in enumerate(errs)]
        notes, _ = review.residual_figure(items, 0.5)
        tone = {tuple(n["at"]["world"]): n["tone"] for n in notes if n["kind"] == "circle" and "world" in n["at"]}
        self.assertEqual(tone[(7.0, 1.0, 2.0)], "warning", "0.9 px is beyond the 0.5 px gate")
        self.assertEqual({v for k, v in tone.items() if k != (7.0, 1.0, 2.0)}, {"neutral"},
                         "ranked but ordinary: not a warning")

    def test_every_leader_ends_at_a_ring_of_its_own_colour_and_the_figure_is_one_sided(self):
        from tools.factorgraph import review
        errs = [0.05, 0.4, 0.1, 0.38, 0.12, 0.39, 0.37, 0.08, 2.5]
        items = [{"point": f"m{i}c0", "world": [float(i), 1.0, 2.0], "err": e} for i, e in enumerate(errs)]
        notes, traced = review.residual_figure(items, None, what="edge point")
        self.assertEqual(traced, {"m8c0", "m1c0", "m5c0", "m3c0"})
        rings = {tuple(n["at"]["world"]): n["tone"] for n in notes if n["kind"] == "circle" and "world" in n["at"]}
        leaders = [n for n in notes if n["kind"] == "line" and "world" in n["to"]]
        self.assertEqual(len(leaders), 4)
        for ld in leaders:
            self.assertEqual(rings.get(tuple(ld["to"]["world"])), ld["tone"], "a leader ends at its own ring")
        self.assertEqual(len(rings), 4, "only the traced places are ringed by the figure")
        # one-sided: nothing of the figure lies below its 0
        zero = max(n["at"]["screen"][1] for n in notes if n["kind"] == "callout" and n["text"] == "0")
        ys = [a["screen"][1] for n in notes for k in ("at", "from", "to") if k in n
              for a in [n[k]] if "screen" in a]
        self.assertLessEqual(max(ys), zero + 1e-9)
        self.assertTrue(any(n["kind"] == "callout" and n["text"].startswith("residual per edge point") for n in notes))

    def test_the_review_lists_every_kind_of_evidence_with_its_share_and_its_gate(self):
        import tempfile
        from pathlib import Path as P
        from tools.factorgraph import review
        sol = {"residuals": [
            {"id": "a", "type": "reprojection", "kind": "measurement", "enabled": True, "chi2": 2.0, "dof": 2,
             "inlier": True, "source": "photo-01"},
            {"id": "b", "type": "reprojection", "kind": "measurement", "enabled": True, "chi2": 12.0, "dof": 2,
             "inlier": False, "source": "photo-02"},
            {"id": "c", "type": "scan_point", "kind": "measurement", "enabled": True, "chi2": 3.0, "dof": 3,
             "inlier": True},
            {"id": "d", "type": "part_outline", "kind": "measurement", "enabled": True, "chi2": 40.0, "dof": 10,
             "outsideGate": 2, "inlier": False},
            {"id": "e", "type": "part_prior", "kind": "regulariser", "enabled": True, "chi2": 3.0, "dof": 11},
            {"id": "f", "type": "control_prior", "enabled": False}]}
        rows = review.contributions(sol)
        self.assertEqual([r["type"] for r in rows], ["part_outline", "reprojection", "scan_point", "part_prior"],
                         "largest share first; a disabled factor contributes nothing")
        by = {r["type"]: r for r in rows}
        self.assertAlmostEqual(sum(r["share"] for r in rows), 1.0)
        self.assertAlmostEqual(by["part_outline"]["share"], 40 / 60)
        self.assertEqual(by["part_outline"]["outsideGate"], 2, "a block's gate counts its groups")
        self.assertEqual(by["reprojection"]["outsideGate"], 1)
        self.assertEqual(by["reprojection"]["sources"], ["photo-01", "photo-02"])
        self.assertAlmostEqual(by["scan_point"]["chi2PerDof"], 1.0)
        self.assertAlmostEqual(by["reprojection"]["worstRms"], 6 ** 0.5)
        self.assertEqual(by["part_prior"]["kind"], "regulariser")
        with tempfile.TemporaryDirectory() as d:
            out = P(d) / "c.png"
            review._contributions_picture(rows, out, 60.0)
            self.assertGreater(out.stat().st_size, 1000)

    def test_a_detected_corner_is_lifted_onto_its_pixels_ray_at_the_asked_depth(self):
        import numpy as np
        from tools.factorgraph import review, se3
        K = np.array([[800.0, 0, 640], [0, 800.0, 480], [0, 0, 1]])
        R, c = np.eye(3), np.array([1.0, 2.0, 3.0])
        P = np.array([[4.0, -1.0, 13.0]])
        uv, z = se3.project_points(K, R, c, P)
        np.testing.assert_allclose(review._lift(K, R, c, uv[0], float(z[0])), P[0], atol=1e-9)

    def test_a_crowded_photo_keeps_its_box_plot_and_its_largest_residuals_within_a_views_notes(self):
        from tools.factorgraph import review
        items = [{"point": f"m{i}c0", "px": [float(i), float(i)], "world": [float(i), 0.0, 0.0], "err": 0.001 * i}
                 for i in range(120)]
        plot = review._box_plot_on_screen(items, 0.2)
        shown = review._corners_that_fit(items, len(plot))
        self.assertLessEqual(len(plot) + 2 * len(shown), review.VIEW_NOTES)
        self.assertEqual(shown[0]["point"], "m119c0", "the largest residual is kept")
        self.assertEqual(len(review._corners_that_fit(items[:10], len(plot))), 10, "a photo that fits keeps all")


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAVE, "needs opencv and scipy")
class ReviewWithoutMarkers(unittest.TestCase):
    """A reconstruction from photos alone (no markers, no control) whose model was built from the solve: the
    review makes its deck, and a relative evidence path is not joined twice (Codex's L1 run hit both)."""

    def _write(self, root):
        import json
        import os
        import cv2
        from tools.factorgraph import se3
        ev_dir = root / "ev"
        (ev_dir / "photos").mkdir(parents=True)
        cv2.imwrite(str(ev_dir / "photos" / "p1.png"), np.full((240, 320, 3), 128, np.uint8))
        K1 = [[300.0, 0, 159.5], [0, 300.0, 119.5], [0, 0, 1]]
        (ev_dir / "evidence.json").write_text(json.dumps({"photos": [{"id": "photo-01", "image": "photos/p1.png",
                                                                       "K": K1, "distortion": None}]}))
        R, c = se3.look_at([0.0, -6.0, 1.5], [0.0, 0.0, 1.0]), np.array([0.0, -6.0, 1.5])
        pts = {"a": [-1.0, 0.0, 0.0], "b": [1.0, 0.0, 0.0], "c": [0.0, 0.0, 2.0]}
        res = []
        for k, p in pts.items():
            uv, _ = se3.project_points(np.array(K1), R, c, np.array([p]))
            res.append({"id": f"r/{k}", "type": "reprojection", "enabled": True, "nodes": ["photo-01", k],
                        "measurement": (uv[0] + 0.1).tolist(), "sigma": 0.1, "source": "test",
                        "whitened": [1.0, 1.0], "chi2": 2.0, "dof": 2, "inlier": True})
        sol = {"version": "v", "evidenceHash": "h", "settings": {"gaugeFixed": True},
               "estimates": {"photo-01": {"R": R.tolist(), "c": c.tolist()}, **{k: {"p": p} for k, p in pts.items()}},
               "covariance": {}, "residuals": res, "cost": 3.0, "iterations": 1, "converged": True, "message": ""}
        (root / "solution.json").write_text(json.dumps(sol))
        (root / "model.ifc").write_text("ISO-10303-21;\nEND-ISO-10303-21;\n")
        return os.getcwd()

    def test_a_model_built_from_the_solve_gets_its_deck_from_a_relative_evidence_path(self):
        import os
        import tempfile
        from pathlib import Path
        from tools.factorgraph import review as RV
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            old = self._write(root)
            os.chdir(root)
            try:
                none = RV.review(Path("ev/evidence.json"), Path("solution.json"), Path("out1"),
                                 model_ifc=Path("model.ifc"), project_id="P9003")
                self.assertIsNone(none["deck"])
                self.assertIn("model_in_solve_frame", next(s for s in none["slides"] if s["slide"] == "deck")["about"])
                doc = RV.review(Path("ev/evidence.json"), Path("solution.json"), Path("out2"),
                                model_ifc=Path("model.ifc"), project_id="P9003", model_in_solve_frame=True)
            finally:
                os.chdir(old)
            self.assertIsNotNone(doc["deck"], "the deck is made")
            self.assertTrue(any(s.get("slide") == "photo-01" and s.get("factors") == 3 for s in doc["slides"]))


class SceneL1(unittest.TestCase):
    def test_every_face_faces_out_with_its_picture_upright(self):
        from tools.factortest import scene as S
        spec = S.load("L1")
        faces = {f["id"]: f for f in S.box_faces(spec)}
        for f in faces.values():
            u, v, n = f["axes"]
            np.testing.assert_allclose(np.cross(u, v), n, atol=1e-12)
            box = next(b for b in S.all_boxes(spec) if f["id"].startswith(b["id"] + "-"))
            middle = (np.asarray(box["min"]) + np.asarray(box["max"])) / 2
            self.assertGreater(float((np.asarray(f["centre"]) - middle) @ n), 0, f"{f['id']} faces out")
        np.testing.assert_allclose(faces["hall-y-"]["axes"][1], [0, 0, 1])
        self.assertEqual(faces["tower-y+"]["size"], [4.0, 8.0])
        self.assertNotIn("hall-z-", faces, "the floor stands on the ground")

    def test_where_the_tower_stands_against_the_hall_only_the_open_part_is_drawn(self):
        from tools.factortest import scene as S
        end = next(f for f in S.box_faces(S.load("L1")) if f["id"] == "hall-x+")
        self.assertEqual(end["size"], [2.0, 4.0])
        np.testing.assert_allclose(end["centre"], [8.0, -1.0, 2.0])

    def test_every_planned_photo_holds_every_corner_and_they_go_round(self):
        from tools.factorgraph import se3
        from tools.factortest import capture as C, scene as S
        spec = S.load("L1")
        K = C.intrinsics(spec["image"])
        P = S.subject_outline(spec)
        self.assertEqual(len(P), 16, "the blocks' corners (L1 has no figure: its one scale is the tape)")
        cams = C.plan(spec, "C1", 0)
        self.assertLessEqual(len(cams), 10, "at most 10 photos of evidence")
        for cam in cams:
            uv, z = se3.project_points(K, cam["R"], cam["c"], P)
            self.assertTrue((z > 0).all() and (uv[:, 0] > 0).all() and (uv[:, 0] < 1279).all())
        mid = S.subject_middle(spec)[:2]
        np.testing.assert_allclose(mid, [7.0, 1.0], err_msg="the aim is the blocks' middle")
        az = sorted(np.degrees(np.arctan2(c["c"][1] - mid[1], c["c"][0] - mid[0])) % 360 for c in cams)
        self.assertLess(float(np.diff(az + [az[0] + 360]).max()), 90.0, "spread all round: no quarter left out")
        with self.assertRaises(ValueError):
            S.load("L1", "cathedral")

    def test_a_face_is_a_power_of_two_picture_that_repeats_nowhere(self):
        import tempfile
        from pathlib import Path
        import cv2
        from tools.factortest import scene as S
        f = next(f for f in S.box_faces(S.load("L1")) if f["id"] == "hall-y-")
        with tempfile.TemporaryDirectory() as d:
            img = cv2.imread(str(S.pattern_image(f, Path(d) / "a.png")), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(img.shape, (256, 512))
            left, right = img[:, :256].astype(int), img[:, 256:].astype(int)
            self.assertGreater(np.abs(left - right[:, ::-1]).mean(), 10, "its halves are not mirror images")
            with self.assertRaises(ValueError):
                S.pattern_image({**f, "size": [8.0, 3.0]}, Path(d) / "bad.png")


class Sun(unittest.TestCase):
    def test_at_solar_noon_on_the_june_solstice_the_sun_stands_due_south_at_the_textbook_height(self):
        from tools.factorgraph import sun
        el, az = max((sun.position(55.6761, 12.5683, "2026-06-21T13:00:00+02:00", s)[::-1]
                      for s in range(0, 3600, 20)))
        self.assertAlmostEqual(el, 90 - 55.6761 + 23.437, delta=0.02)
        self.assertAlmostEqual(az, 180.0, delta=0.3)
        with self.assertRaises(ValueError):
            sun.position(55.0, 12.0, "2026-06-21T13:00:00")  # no offset: the hour alone says nothing

    def test_the_light_godot_draws_travels_away_from_the_sun(self):
        from tools.factorgraph import se3, sun
        for az, el, h in ((222.9, 52.1, 20.0), (134.5, 28.8, -35.0), (10.0, 5.0, 300.0)):
            L = sun.godot_light(az, el, h)
            p, y = np.radians(L["pitch"]), np.radians(L["yaw"])
            travel_godot = np.array([-np.sin(y) * np.cos(p), np.sin(p), -np.cos(y) * np.cos(p)])  # YXZ, along -Z
            np.testing.assert_allclose(se3.R_PROJECT_GODOT @ -travel_godot, sun.toward_sun(az, el, h), atol=1e-12)
        with self.assertRaises(ValueError):
            sun.godot_light(10.0, -2.0)

    def _shadow_graph(self, stated, clock_sigma=60.0, heading_prior=(0.0, 180.0)):
        """A 2 m pole at the origin and its shadow, true heading 20 deg at 15:00; the points pinned by priors."""
        from tools.factorgraph import graph as G, sun
        az, el = sun.position(55.6761, 12.5683, "2026-06-21T15:00:00+02:00")
        top = np.array([0.0, 0.0, 2.0])
        s = sun.toward_sun(az, el, 20.0)
        tip = top - s * (2.0 / s[2])
        g = G.Graph()
        g.add_node(G.Node("heading", "heading", [], {"v": [heading_prior[0]]}))
        g.add_node(G.Node("clock", "clock", [], {"v": [0.0]}))
        g.add_node(G.Node("geo", "geo", [], {"v": [55.6761, 12.5683]}))
        g.add_node(G.Node("top", "tie_point", [], {"p": top}))
        g.add_node(G.Node("tip", "tie_point", [], {"p": tip}))
        g.add_factor(G.Factor("hp", "heading_prior", ["heading"], heading_prior[0], heading_prior[1], "none"))
        g.add_factor(G.Factor("cp", "clock_prior", ["clock"], 0.0, clock_sigma, "phone clock"))
        g.add_factor(G.Factor("gp", "geo_prior", ["geo"], [55.6761, 12.5683], 0.001, "phone"))
        g.add_factor(G.Factor("t", "control_prior", ["top"], top, 0.001, "test"))
        g.add_factor(G.Factor("s", "control_prior", ["tip"], tip, 0.001, "test"))
        g.add_factor(G.Factor("sun", "sun_shadow", ["heading", "clock", "geo", "top", "tip"], {"when": stated},
                              0.003, "the sun"))
        return g

    def test_a_shadow_at_a_known_place_and_time_gives_north(self):
        from tools.factorgraph import graph as G
        sol = G.solve(self._shadow_graph("2026-06-21T15:00:00+02:00"))
        self.assertTrue(sol.converged)
        self.assertAlmostEqual(float(sol.estimates["heading"]["v"][0]), 20.0, delta=0.05)
        self.assertLess(float(np.sqrt(sol.covariance["heading"][0, 0])), 1.0, "a shadow pins north to a degree")

    def test_a_clock_half_an_hour_wrong_shows_as_a_residual_not_a_silent_turn(self):
        from tools.factorgraph import graph as G
        # heading known to 0.2 deg (say, from a map): the wrong clock cannot hide in it
        sol = G.solve(self._shadow_graph("2026-06-21T14:30:00+02:00", heading_prior=(20.0, 0.2)))
        bad = [r for r in sol.residuals if r["enabled"] and not r["inlier"]]
        self.assertTrue(bad, "a 30 minute error in the stated time is outside the gate somewhere")
        self.assertTrue({r["type"] for r in bad} <= {"clock_prior", "sun_shadow", "heading_prior"})

    def test_the_figure_gives_the_scale(self):
        from tools.factorgraph import graph as G
        g = G.Graph()
        g.add_node(G.Node("a", "tie_point", [], {"p": [0.0, 0.0, 0.0]}))
        g.add_node(G.Node("b", "tie_point", [], {"p": [0.0, 0.0, 0.7]}))
        g.add_factor(G.Factor("fix", "control_prior", ["a"], [0.0, 0.0, 0.0], 1e-4, "gauge"))
        g.add_factor(G.Factor("dir", "control_prior", ["b"], [0.0, 0.0, 0.7], 10.0, "direction only"))
        g.add_factor(G.Factor("one", "length", ["a", "b"], 1.0, 0.002, "the figure 1"))
        sol = G.solve(g)
        self.assertAlmostEqual(float(np.linalg.norm(sol.estimates["b"]["p"])), 1.0, delta=1e-3)


class Observed(unittest.TestCase):
    """A graph from named points (no markers): L1's corners and the figure seen through L1's planned cameras, a
    tower corner's shadow, the figure's size, the place and the time. North and the scale come out."""

    def _doc(self, stated="2026-06-21T15:00:00+02:00"):
        from tools.factorgraph import se3, sun
        from tools.factortest import capture as C, scene as S
        # L1 has no figure (its one scale is the tape): one is stood beside it here, as named points to read
        spec = {**S.load("L1"), "scaleFigure": {"at": [-3.0, -4.0], "height": 1.0, "sigma": 0.002}}
        truth = S.scene_truth(spec)
        az, el = sun.position(spec["geo"]["latitude"], spec["geo"]["longitude"], spec["sun"]["time"])
        s = sun.toward_sun(az, el, spec["geo"]["headingDeg"])
        truth["towerc7shadow"] = truth["towerc7"] - s * (truth["towerc7"][2] / s[2])
        K = C.intrinsics(spec["image"])
        rng = np.random.default_rng(5)
        photos, obs = [], []
        for cam in C.plan(spec, "C1", 0):
            photos.append({"id": cam["id"], "K": K.tolist()})
            uv, z = se3.project_points(K, cam["R"], cam["c"], np.array(list(truth.values())))
            for (k, _), p, zz in zip(truth.items(), uv, z):
                if zz > 0 and 0 <= p[0] < 1280 and 0 <= p[1] < 960:
                    obs.append({"photo": cam["id"], "point": k, "px": (p + rng.normal(0, 0.1, 2)).tolist(),
                                "sigmaPx": 0.1})
        a, b = "onestemc7", "onefootc3"
        return {"photos": photos,
                "points": {k: {"p": (v + rng.normal(0, 0.15, 3)).tolist()} for k, v in truth.items()},
                "observations": obs,
                "lengths": [{"a": a, "b": b, "m": float(np.linalg.norm(truth[a] - truth[b])), "sigma": 0.002,
                             "source": "the figure's drawing"}],
                "where": {"latitude": spec["geo"]["latitude"], "longitude": spec["geo"]["longitude"],
                          "sigmaDeg": 0.001},
                "when": {"time": stated, "sigmaS": 60},
                "shadows": [{"caster": "towerc7", "shadow": "towerc7shadow", "sigmaRad": 0.003}]}, truth

    def test_the_figure_gives_scale_and_the_shadow_gives_north(self):
        from tools.factorgraph import graph as G, observed as O
        doc, truth = self._doc()
        g, rep = O.build(doc, log=lambda *_: None)
        self.assertEqual(rep["photosPlaced"], 8)
        sol = G.solve(g)
        self.assertTrue(sol.converged)
        est = {k: v["p"] for k, v in sol.estimates.items() if "p" in v}
        tower_h = float(np.linalg.norm(est["towerc7"] - est["towerc3"]))
        self.assertAlmostEqual(tower_h, 8.0, delta=0.03, msg="the 1 m figure scales an 8 m tower")
        # the frame is the first photo's initial pose, a little off the truth's: the solved +Y's bearing is the
        # truth's 20 deg plus where that +Y points in the truth frame
        from tools.factorgraph import se3
        ks = list(truth)
        _, R, _ = se3.umeyama(np.array([est[k] for k in ks]), np.array([truth[k] for k in ks]), with_scale=True)
        y_in_truth = R @ [0.0, 1.0, 0.0]
        expected = 20.0 + float(np.degrees(np.arctan2(y_in_truth[0], y_in_truth[1])))
        h = float(sol.estimates["heading"]["v"][0]) % 360
        sigma = float(np.sqrt(sol.covariance["heading"][0, 0]))
        self.assertLess(sigma, 1.0, "one shadow pins north to under a degree")
        self.assertLess(abs(h - expected), 3 * sigma, f"north from the shadow: {h:.2f} against {expected:.2f} deg")

    def test_shadows_without_a_place_and_a_time_are_refused(self):
        from tools.factorgraph import observed as O
        doc, _ = self._doc()
        doc.pop("when")
        with self.assertRaises(ValueError):
            O.build(doc, log=lambda *_: None)


class SceneL3(unittest.TestCase):
    def test_between_30_and_70_percent_of_the_sphere_stands_above_ground_and_seeds_differ(self):
        from tools.factortest import scene as S
        for v in ("textured", "uniform"):
            spec = S.load("L3", v)
            fs = [S.sphere_truth(spec, s)["visibleFraction"] for s in spec["seeds"]]
            self.assertTrue(all(0.3 <= f <= 0.7 for f in fs))
            self.assertGreater(max(fs) - min(fs), 0.15, "the seeds spread over the range")
            t = S.sphere_truth(spec, 3)
            top = S.sphere_points(spec, 3)["balltop"]
            self.assertAlmostEqual(top[2], 2 * t["radius"] * t["visibleFraction"], places=12)
            for k in range(8):  # the ring lies on the ground and on the sphere
                p = S.sphere_points(spec, 3)[f"ballg{k}"]
                self.assertAlmostEqual(p[2], 0.0)
                self.assertAlmostEqual(float(np.linalg.norm(p - t["centre"])), t["radius"], places=12)

    def test_every_planned_photo_holds_the_sphere_and_the_figure(self):
        from tools.factorgraph import se3
        from tools.factortest import capture as C, scene as S
        spec = S.load("L3")
        K = C.intrinsics(spec["image"])
        P = S.subject_outline(spec)
        for seed in (0, 1):
            for cam in C.plan(spec, "C1", seed):
                uv, z = se3.project_points(K, cam["R"], cam["c"], P)
                self.assertTrue((z > 0).all() and (uv[:, 0] > 0).all() and (uv[:, 0] < 1279).all()
                                and (uv[:, 1] > 0).all() and (uv[:, 1] < 959).all())

    def test_the_sphere_picture_wraps_without_a_border_and_the_uniform_one_is_plain(self):
        import tempfile
        from pathlib import Path
        import cv2
        from tools.factortest import scene as S
        with tempfile.TemporaryDirectory() as d:
            img = cv2.imread(str(S.sphere_image(S.load("L3", "textured"), Path(d) / "t.png")), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(img.shape, (1024, 2048))
            self.assertGreater(float(img[:, :4].mean()), 60, "no dark border down the seam")
            flat = cv2.imread(str(S.sphere_image(S.load("L3", "uniform"), Path(d) / "u.png")), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(int(flat.min()), int(flat.max()))

    def test_the_figure_is_one_metre_tall_and_its_drawing_matches_the_blocks(self):
        from tools.factortest import scene as S
        spec = S.load("L3")
        fig = S.figure_boxes(spec)
        self.assertEqual(max(b["max"][2] for b in fig), 1.0)
        d = S.figure_drawing(spec)
        self.assertEqual([b["name"] for b in d["blocks"]], ["stem", "foot", "flag"])
        self.assertEqual(d["blocks"][0]["min"], [0.0, 0.0, 0.0])
        light = S.sun_light(spec)
        self.assertAlmostEqual(light["elevationDeg"], 28.8, delta=0.1)


class ShadowCheck(unittest.TestCase):
    """The shadow check's closed-form sphere shadow: the signed distance of a ground point to the true edge."""

    def test_signed_edge_under_inside_and_behind(self):
        from tools.factortest import shadow_check as SC
        toward = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)  # the sun 45 deg up, toward +X
        g = np.array([[-1.0, 0.0, 0.0],   # its ray toward the sun passes the centre: deepest shadow
                      [-1.0, 2.0, 0.0],   # passes 2 m from the centre: 1 m outside the shadow
                      [-1.0, 0.5, 0.0],   # 0.5 m from the centre: inside by 0.5 m
                      [5.0, 0.0, 0.0]])   # the sphere is behind it: no shadow possible
        e = SC.signed_edge(g, np.array([0.0, 0.0, 1.0]), 1.0, toward)
        np.testing.assert_allclose(e[:3], [-1.0, 1.0, -0.5], atol=1e-12)
        self.assertTrue(np.isnan(e[3]))

    def test_shadow_check_needs_a_timed_sphere(self):
        from pathlib import Path

        from tools.factortest import scene as S, shadow_check as SC
        with self.assertRaises(ValueError):
            SC.check(S.load("L1"), Path("."))


class SceneL4(unittest.TestCase):
    """L4: two sunk spheres that run into each other, one a 157 m dome."""

    def test_spheres_overlap_at_every_drawn_fraction(self):
        from tools.factortest import scene as S
        for variant in ("textured", "uniform"):
            spec = S.load("L4", variant)
            for seed in range(10):
                dome, ball = S.spheres_truth(spec, seed)
                self.assertEqual((dome["id"], dome["radius"]), ("dome", 78.5))
                for t in (dome, ball):
                    self.assertTrue(0.3 <= t["visibleFraction"] <= 0.7)
                ring = [np.sqrt(t["radius"] ** 2 - t["centre"][2] ** 2) for t in (dome, ball)]
                self.assertLess(np.linalg.norm(dome["centre"][:2] - ball["centre"][:2]), sum(ring))
                self.assertNotEqual(dome["visibleFraction"], ball["visibleFraction"])  # each its own draw

    def test_points_inside_the_other_sphere_are_left_out(self):
        from tools.factortest import scene as S
        spec = S.load("L4")
        ts = S.spheres_truth(spec, 0)
        pts = S.sphere_points(spec, 0)
        self.assertIn("dometop", pts)
        self.assertIn("balltop", pts)
        self.assertLess(len(pts), 18)  # some ground points of each lie inside the other
        for name, p in pts.items():
            for t in ts:
                if not name.startswith(t["id"]):
                    self.assertGreater(np.linalg.norm(p - t["centre"]), t["radius"])

    def test_the_first_sphere_draws_as_l3_did_and_the_figure_scales(self):
        from tools.factortest import scene as S
        l3 = S.load("L3")
        self.assertEqual([s["id"] for s in S.spheres(l3)], ["ball"])
        f = float(np.random.default_rng([40_000, 3]).uniform(0.3, 0.7))
        self.assertAlmostEqual(S.sphere_truth(l3, 3)["visibleFraction"], f)
        stem = S.figure_boxes(S.load("L4"))[0]
        self.assertAlmostEqual(stem["max"][0] - stem["min"][0], 1.6)
        self.assertAlmostEqual(stem["max"][2], 8.0)
        self.assertEqual(S.figure_drawing(S.load("L4"))["heightM"], 8.0)

    def test_three_of_ten_photos_are_from_a_drone_and_the_rest_are_drawn_as_before(self):
        import copy

        from tools.factortest import capture as C
        from tools.factortest import scene as S
        spec = S.load("L4")
        for seed in range(3):
            cams = C.plan(spec, "C1", seed)
            self.assertEqual(len(cams), 10)
            up = [i for i, c in enumerate(cams) if c["c"][2] > 2.0]
            self.assertEqual(up, [1, 5, 8])   # spread round the ring
            for i in up:
                self.assertTrue(80.0 <= cams[i]["c"][2] <= 200.0)
            flat = copy.deepcopy(spec)
            del flat["capture"]["C1"]["high"]
            ground = C.plan(flat, "C1", seed)
            for i, (a, b) in enumerate(zip(cams, ground)):
                np.testing.assert_allclose(a["c"][:2], b["c"][:2], atol=1e-9)   # same azimuth and distance
                if i not in up:
                    np.testing.assert_allclose(a["R"], b["R"], atol=1e-12)


class Suite(unittest.TestCase):
    def test_a_seed_given_twice_is_refused(self):
        from tools.factortest import cli
        self.assertEqual(cli._seeds("0-2,5", []), [0, 1, 2, 5])
        with self.assertRaises(SystemExit):
            cli._seeds("0-3,2", [])

    def test_a_narrowed_suite_keeps_the_other_groups_of_the_baseline(self):
        import tempfile
        from pathlib import Path
        from unittest import mock
        from tools.factortest import run as R
        spec = {"level": "LX"}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(R, "BASELINES", Path(d)):
            R.write_baseline(spec, {"groups": {"C1/E1/T0": {"metrics": {"a": 1}}, "C2/E1/T0": {"metrics": {"a": 2}}}})
            R.write_baseline(spec, {"groups": {"C1/E1/T0": {"metrics": {"a": 3}}}})
            groups = R.load_baseline("LX")["groups"]
        self.assertEqual(groups, {"C1/E1/T0": {"metrics": {"a": 3}}, "C2/E1/T0": {"metrics": {"a": 2}}})
