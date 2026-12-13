"""L5's tube (tools/factortest/tube.py): a smooth tube that never folds through itself, wears its skin outward,
and whose truth the scoring can trust."""

from __future__ import annotations

import json
import struct
import unittest

import numpy as np

try:
    import cv2  # noqa: F401
    import scipy  # noqa: F401
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False


@unittest.skipUnless(HAVE, "needs opencv and scipy")
class L5Tube(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools.factortest import scene as S
        cls.spec = S.load("L5")
        cls.w = cls.spec["tube"]

    def test_every_seed_bends_no_tighter_than_its_radius_allows_and_faces_out(self):
        from tools.factortest import tube as W
        for seed in range(10):
            t = W.truth(self.w, seed)
            br = W.bend_radius(t["centreline"], self.w["stepM"])
            self.assertTrue((br >= self.w["minBendRadii"] * t["radius"]).all(), f"seed {seed} folds")
            m = W.surface(t)
            P, I = m["positions"], m["indices"]
            fn = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
            real = np.linalg.norm(fn, axis=1) > 1e-6
            facing = (fn * m["normals"][I[:, 0]]).sum(1)
            self.assertEqual(int(((facing <= 0) & real).sum()), 0, f"seed {seed}: a face looks inward")

    def test_the_tube_humps_in_and_out_of_the_ground_with_its_head_reared(self):
        from tools.factortest import tube as W
        t = W.truth(self.w, 3)
        z, r = t["centreline"][:, 2], t["radius"]
        self.assertLess(z[0] + r[0], 0.0, "the tail starts under the ground")
        self.assertAlmostEqual(float(z.max()), self.w["headHeightM"], delta=0.5)
        under = (z + r < 0)[20:-20]
        self.assertGreaterEqual(int(np.sum(np.diff(under.astype(int)) == 1)), 1, "it dips under between humps")
        self.assertGreaterEqual(len([k for k in W.skin_points(self.w, 3) if k.startswith("tubehump")]), 2)
        self.assertAlmostEqual(float(r.max()), self.w["radius"]["body"] + self.w["band"]["extraM"], delta=0.05)
        self.assertAlmostEqual(float(r[-1]), self.w["radius"]["head"], delta=1e-6)
        self.assertTrue(200.0 < t["lengthM"] < 235.0, t["lengthM"])

    def test_its_truth_is_the_seeds_own_and_its_skin_points_lie_on_its_skin(self):
        from tools.factortest import tube as W
        a, b, a2 = W.truth(self.w, 0), W.truth(self.w, 1), W.truth(self.w, 0)
        np.testing.assert_array_equal(a["centreline"], a2["centreline"])
        self.assertFalse(np.allclose(a["controlPoints"], b["controlPoints"]))
        pts = W.skin_points(self.w, 0)
        d = W.surface_distance(np.stack([pts[k] for k in pts if k != "tubetip"]), a)
        self.assertLess(float(np.abs(d).max()), 0.01)
        m = W.surface(a)
        above = m["positions"][m["positions"][:, 2] > 0][::50]
        self.assertLess(float(np.abs(W.surface_distance(above, a)).max()), 0.05, "the mesh is the truth's skin")
        self.assertGreater(float(W.surface_distance(np.array([[1e3, 1e3, 0.0]]), a)[0]), 100.0)

    def test_the_glb_is_one_mesh_in_godots_world(self, tmp=None):
        import tempfile
        from pathlib import Path

        from tools.factorgraph import se3
        from tools.factortest import tube as W
        m = W.surface(W.truth(self.w, 0))
        with tempfile.TemporaryDirectory() as d:
            path = W.write_glb(m, lambda a: np.asarray(a) @ se3.R_PROJECT_GODOT, Path(d) / "w.glb")
            raw = path.read_bytes()
        magic, version, total = struct.unpack("<III", raw[:12])
        self.assertEqual((magic, version, total), (0x46546C67, 2, len(raw)))
        n = struct.unpack("<I", raw[12:16])[0]
        g = json.loads(raw[20:20 + n])
        acc = g["accessors"]
        self.assertEqual(acc[0]["count"], len(m["positions"]))
        self.assertEqual(acc[3]["count"], m["indices"].size)
        top = m["positions"][np.argmax(m["positions"][:, 2])]
        self.assertAlmostEqual(acc[0]["max"][1], float(top[2]), places=3, msg="project Z is Godot's Y")


    def test_a_perfect_result_in_its_own_frame_scores_as_perfect_and_a_fat_one_does_not(self):
        """The scorer, on the truth itself moved into an agent's frame (scale 0.5, turned, shifted)."""
        import tempfile
        from pathlib import Path
        from unittest import mock

        from tools.factorgraph import se3
        from tools.factortest import score as SC
        from tools.factortest import tube as W
        t = W.truth(self.w, 3)
        m = W.surface(t)
        Rg = se3.so3_exp([0.0, 0.0, np.radians(30.0)])
        sc, sh = 0.5, np.array([10.0, -4.0, 0.0])

        def agent(p):            # true frame -> the agent's
            return sc * (np.asarray(p) @ Rg) + sh
        cams, est = [], {}
        cov6 = {"order": ["rx", "ry", "rz", "cx", "cy", "cz"], "matrix": (np.eye(6) * 1e-6).tolist()}
        for i in range(5):
            c = np.array([300 * np.cos(i), 300 * np.sin(i), 2.0 + 50 * (i % 2)])
            R = se3.look_at(c, np.zeros(3))
            cams.append({"R_project_cam": R.tolist(), "centre": c.tolist()})
            est[f"photo-{i + 1:02d}"] = {"R": (R.T @ Rg).tolist(), "centre": agent(c).tolist(), "covariance": cov6}
        heading = 50.0
        scene = {"tube": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in t.items()},
                 "spec": {"scaleFigure": {"at": [0.0, -120.0]}}, "geo": {"headingDeg": heading}}
        y_true = Rg @ np.array([0.0, 1.0, 0.0])
        given = (heading + np.degrees(np.arctan2(y_true[0], y_true[1]))) % 360
        line = t["centreline"][::40]
        n = len(line)
        result = {"version": "1.0", "level": "L5", "frame": "the truth turned, halved and shifted, Z up, metres",
                  "cameras": est,
                  "shape": {"tube.centreline": {"value": agent(line).tolist(), "covariance": (np.eye(3 * n) * 0.01).tolist()},
                            "tube.radius": {"value": (sc * t["radius"][::40]).tolist(),
                                            "covariance": (np.eye(n) * 0.0025).tolist()}},
                  "heading": {"bearingDeg": given, "sigmaDeg": 0.5},
                  "scale": {"reference": "figure", "residual": 0.0, "unit": "m"},
                  "solve": {"cost": 1.0, "iterations": 3, "converged": True},
                  "families": [{"name": "outline_line", "kind": "measurement", "rowsBefore": 10, "rowsAfter": 5}],
                  "unused": []}

        class Fake:
            def __init__(self, grow):
                n = m["normals"]
                self.vertices = agent(m["positions"] + grow * n)
                self.triangles = m["indices"].astype(int)
                self.tri_element = np.zeros(len(m["indices"]), int)
                self.elements = [object()]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
            (d / "cameras.json").write_text(json.dumps({"cameras": cams}), encoding="utf-8")
            (d / "result.json").write_text(json.dumps(result), encoding="utf-8")
            (d / "x.ifc").write_text("", encoding="utf-8")   # the model is the fake below; the file must exist
            with self.assertRaises(SystemExit):
                SC.score(d, d / "result.json", d / "missing.ifc")
            with mock.patch("tools.survey.scene.Scene.from_ifc", return_value=Fake(0.0)):
                good = SC.score(d, d / "result.json", d / "x.ifc", spacing=0.5)
            with mock.patch("tools.survey.scene.Scene.from_ifc", return_value=Fake(1.0)):
                fat = SC.score(d, d / "result.json", d / "x.ifc", spacing=0.5)
            # the layout run 4 wrote (cameras with c, no covariance, no families) is refused, with its reasons
            (d / "old.json").write_text(json.dumps({"cameras": {k: {"R": v["R"], "c": v["centre"]} for k, v in est.items()},
                                                    "headingDeg": given}), encoding="utf-8")
            with self.assertRaises(SC.ResultError) as refused:
                SC.score(d, d / "old.json", d / "x.ifc")
        self.assertTrue(any("centre: required" in r for r in refused.exception.reasons))
        self.assertAlmostEqual(good["alignment"]["scale"], 2.0, places=6)
        self.assertLess(good["cameras"]["positionMaxM"], 1e-6)
        self.assertLess(good["cameras"]["rotationMaxDeg"], 1e-6)
        surface = good["shape"]["tube"]["surface"]
        self.assertLess(surface["modelToTruth"]["p95M"], 0.03)
        self.assertGreater(surface["truthToModel"]["within0.5m"], 0.99)
        self.assertLess(good["shape"]["tube"]["tube"]["centrelineAcrossM"]["maxM"], 1e-6)
        self.assertLess(good["shape"]["tube"]["tube"]["radiusM"]["maxM"], 1e-6)
        self.assertAlmostEqual(good["heading"]["error"][0], 0.0, places=5)
        fat_surface = fat["shape"]["tube"]["surface"]
        self.assertAlmostEqual(fat_surface["modelToTruth"]["meanSignedM"], 1.0, delta=0.05, msg="1 m fatter, outside")
        self.assertLess(fat_surface["truthToModel"]["within0.5m"], 0.05)


if __name__ == "__main__":
    unittest.main()
