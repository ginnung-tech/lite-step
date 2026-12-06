"""The survey's sensor seam (tools/survey/sensor.py) and the parity measure (tools/survey/parity.py).

Datum itself is exercised by `test_datum_sensor_matches_the_ray_caster` only when $LITE_STEP_TEST_DATUM names a Datum
source and $GODOT_BIN a Godot build; everything else runs on the ray caster and fakes."""
from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tools.survey import parity, sensor
from tools.survey.camera import OrthoCamera, PerspectiveCamera
from tools.survey.raycast import Raycaster, Frame
from tools.survey.scene import Element, Scene


def _box(x0, y0, z0, x1, y1, z1):
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return v, np.array(f)


def _scene() -> Scene:
    return Scene.from_meshes([("A", "wall", "IfcWall", *_box(0, 0, 0, 4, 0.3, 3)),
                              ("B", "column", "IfcColumn", *_box(1, -2, 0, 1.4, -1.6, 3)),
                              ("C", "slab", "IfcSlab", *_box(-1, -3, -0.2, 5, 1, 0))])


class LensRemap(unittest.TestCase):
    """A distorted camera is sensed as a larger pinhole picture, remapped: the ray caster, which casts the distorted
    rays itself, must see the same thing pixel for pixel (bar the nearest-pixel rounding at edges)."""

    def test_remap_matches_casting_distorted_rays(self):
        scene = _scene()
        caster = Raycaster(scene)
        base = PerspectiveCamera.look_at((6, -7, 4), (2, 0, 1), 55.0, 160, 100)
        cam = PerspectiveCamera(base.position, base.direction, base.up, base.fov_v_deg, 160, 100, (83.0, 47.5),
                                (-0.15, 0.04, 0.001, -0.0005, 0.0))
        plan = sensor._pinhole_plan(cam)
        self.assertIsNotNone(plan.remap)
        self.assertNotIn("distortion", plan.wire)
        pin = PerspectiveCamera.from_contract(plan.wire)
        self.assertGreaterEqual(pin.image_w, 2 * 160)  # oversampled, and barrel distortion makes it larger still
        got = plan.finish(caster.render(pin))
        want = caster.render(cam)
        self.assertEqual(got.element.shape, (100, 160))
        same = (got.element == want.element).mean()
        self.assertGreater(same, 0.98)
        both = (got.element == want.element) & (want.element >= 0)
        err = np.abs(got.depth[both] - want.depth[both]) / want.depth[both]
        # Inside faces the interpolated depth is exact; at element edges (many, in a 160 x 100 picture) the
        # nearest pixel's ray is up to half a pixel away.
        self.assertLess(float(np.median(err)), 1e-3)
        self.assertGreater(float((err < 5e-3).mean()), 0.95)

    def test_pinhole_and_ortho_go_through_unchanged(self):
        cam = PerspectiveCamera.look_at((6, -7, 4), (2, 0, 1), 55.0, 64, 40)
        plan = sensor._pinhole_plan(cam)
        self.assertIsNone(plan.remap)
        self.assertEqual(plan.wire, cam.to_contract())
        o = OrthoCamera((0, 1, 0), (0, 0, 1), 20.0, 1.0, 10.0, 50.0, 64, 40)
        self.assertEqual(sensor._pinhole_plan(o).wire, o.to_contract())


class DatumReading(unittest.TestCase):
    """Datum's raw buffers become the survey's Frame: n - 1 indexes, 0 is nothing, inf stays inf, and an engine
    whose numbering disagrees with the bundle is refused (never a silently wrong element)."""

    def _sensor(self, guids):
        s = sensor.DatumSensor.__new__(sensor.DatumSensor)
        s.scene = sensor.DatumScene([Element(i, g, None, "IfcWall") for i, g in enumerate(guids)], [-1] * len(guids),
                                    drawn=len(guids))
        return s

    def _files(self, tmp, ids, depth):
        idp, dp = Path(tmp) / "f-id.u32", Path(tmp) / "f-depth.f32"
        np.asarray(ids, "<u4").tofile(idp)
        np.asarray(depth, "<f4").tofile(dp)
        return {"w": 3, "h": 2, "files": {"id": str(idp), "depth": str(dp)}}

    def test_ids_and_depth(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            fr = self._files(tmp, [[0, 1, 2], [2, 0, 1]], [[np.inf, 1.5, 2.5], [2.25, np.inf, 1.0]])
            f = self._sensor(["A", "B"])._read(fr, {"1": {"globalId": "A"}, "2": {"globalId": "B"}})
            self.assertEqual(f.element.tolist(), [[-1, 0, 1], [1, -1, 0]])
            self.assertEqual(f.depth[0, 1], np.float32(1.5))
            self.assertTrue(np.isinf(f.depth[1, 1]))
            self.assertFalse(Path(fr["files"]["id"]).exists())  # read once, not kept

    def test_ids_of_other_frames_in_the_call_are_fine_and_an_unnamed_id_is_refused(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            fr = self._files(tmp, [[0, 1, 1], [1, 0, 1]], [[1.0] * 3] * 2)
            names = {"1": {"globalId": "A"}, "3": {"globalId": "C"}}  # 3 is in another frame of the call
            f = self._sensor(["A", "B", "C"])._read(fr, names)
            self.assertEqual(int(f.hit.sum()), 4)
            fr = self._files(tmp, [[0, 2, 1], [1, 0, 1]], [[1.0] * 3] * 2)
            with self.assertRaises(sensor.SensorError):
                self._sensor(["A", "B", "C"])._read(fr, names)

    def test_disagreeing_numbering_is_refused(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            fr = self._files(tmp, [[0, 1, 2], [2, 0, 1]], [[1.0] * 3] * 2)
            with self.assertRaises(sensor.SensorError):
                self._sensor(["A", "B"])._read(fr, {"1": {"globalId": "B"}, "2": {"globalId": "A"}})


class DatumTable(unittest.TestCase):
    def test_bounds_cover_the_parts_and_add_the_offset(self):
        boxes = {"p1": {"min": [0, 0, 0], "max": [1, 1, 1]}, "p2": {"min": [2, -1, 0], "max": [3, 0, 4]}}
        els = [Element(0, "p1", None, "IfcBuildingElementProxy"), Element(1, "p2", None, "IfcBuildingElementProxy"),
               Element(2, "slab", None, "IfcSlab")]
        t = sensor.DatumScene(els, [2, 2, -1], drawn=2)
        t._query = boxes.get
        t._offset = np.array([100.0, 200.0, 10.0])
        lo, hi = t.bounds_of([2])
        self.assertEqual(lo.tolist(), [100, 199, 10])
        self.assertEqual(hi.tolist(), [103, 201, 14])
        self.assertEqual(t.group_of(0, -2), 2)
        self.assertEqual(t.ancestors(1), [2])
        with self.assertRaises(ValueError):
            sensor.DatumScene(els[:1], [-1], drawn=1, _query=lambda g: None).bounds_of([0])


class Choosing(unittest.TestCase):
    def test_auto_without_datum_is_the_ray_caster(self):
        with mock.patch.object(sensor, "datum_choice", return_value=None), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LITE_STEP_SENSOR", None)
            s = sensor.open_sensor("x.ifc", "auto", scene=_scene())
        self.assertEqual(s.backend, "raycast")

    def test_the_old_name_drone_still_means_the_ray_caster(self):
        with mock.patch.object(sensor, "datum_choice", return_value=(Path("s"), Path("g"))), \
                mock.patch.object(sensor, "DatumSensor", side_effect=AssertionError("Datum must not be asked")):
            self.assertEqual(sensor.open_sensor("x.ifc", "drone", scene=_scene()).backend, "raycast")
            with mock.patch.dict(os.environ, {"LITE_STEP_SENSOR": "drone"}):
                self.assertEqual(sensor.open_sensor("x.ifc", "auto", scene=_scene()).backend, "raycast")

    def test_datum_asked_without_datum_is_an_error(self):
        with mock.patch.object(sensor, "datum_choice", return_value=None):
            with self.assertRaises(sensor.SensorError):
                sensor.open_sensor("x.ifc", "datum", scene=_scene())

    def test_auto_falls_back_loudly_when_datum_fails(self):
        with mock.patch.object(sensor, "datum_choice", return_value=(Path("s"), Path("g"))), \
                mock.patch.object(sensor, "DatumSensor", side_effect=RuntimeError("no GPU")), \
                self.assertLogs("tools.survey.sensor", "WARNING") as logs:
            os.environ.pop("LITE_STEP_SENSOR", None)
            s = sensor.open_sensor("x.ifc", "auto", scene=_scene())
        self.assertEqual(s.backend, "raycast")
        self.assertIn("no GPU", "".join(logs.output))

    def test_env_overrides_auto(self):
        with mock.patch.dict(os.environ, {"LITE_STEP_SENSOR": "datum"}), \
                mock.patch.object(sensor, "datum_choice", return_value=None):
            with self.assertRaises(sensor.SensorError):
                sensor.open_sensor("x.ifc", "auto", scene=_scene())

    def test_unknown_backend(self):
        with self.assertRaises(ValueError):
            sensor.open_sensor("x.ifc", "blender")


class InView(unittest.TestCase):
    """What a frame shows, closest first, from its own pixels."""

    def test_closest_first_with_share_and_box(self):
        scene = _scene()
        # Looking north: the slab's edge (y -3), the column (y -2..-1.6), the wall (y 0..0.3).
        cam = OrthoCamera((0, 1, 0), (0, 0, 1), 20.0, 1.0, 40.0, 70.0, 120, 80)
        f = Raycaster(scene).render(cam)
        r = sensor.elements_in_view(f, scene, cam)
        names = [e["name"] for e in r["elements"]]
        self.assertEqual(names, ["slab", "column", "wall"])
        col = r["elements"][1]
        self.assertAlmostEqual(col["depthM"], -2.0, places=3)
        self.assertEqual(r["distanceFrom"], "originPlane")
        self.assertEqual(r["elementsTotal"], len(r["elements"]))
        ys, xs = np.nonzero(f.element == 1)
        self.assertEqual(col["screenBox"], [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])
        self.assertAlmostEqual(col["visibleShare"], len(xs) / f.element.size, places=5)

    def test_cut_at_max_and_empty(self):
        scene = _scene()
        cam = OrthoCamera((0, 1, 0), (0, 0, 1), 20.0, 1.0, 40.0, 70.0, 120, 80)
        f = Raycaster(scene).render(cam)
        r = sensor.elements_in_view(f, scene, cam, max_elements=1)
        self.assertEqual(len(r["elements"]), 1)
        self.assertTrue(r["elementsTruncated"])
        self.assertGreater(r["elementsTotal"], 1)
        empty = Frame(np.full((4, 4), -1, np.int32), np.full((4, 4), np.inf, np.float32))
        e = sensor.elements_in_view(empty, scene, PerspectiveCamera.look_at((0, -5, 1), (0, 0, 1), 50.0, 4, 4))
        self.assertEqual((e["elements"], e["elementsTotal"], e["distanceFrom"]), ([], 0, "eye"))


class ParityMeasure(unittest.TestCase):
    def test_identical_frames_pass_and_a_shifted_edge_is_tolerated(self):
        scene = _scene()
        cams = parity.default_cameras(scene.vertices.min(0).astype(float), scene.vertices.max(0).astype(float), 96, 64)
        self.assertEqual([n for n, _ in cams], ["corner0", "corner1", "corner2", "corner3", "distorted", "plan",
                                                "front", "section"])
        caster = Raycaster(scene)
        for name, cam in cams:
            f = caster.render(cam)
            self.assertGreater(f.hit.mean(), 0.05, name)  # every default camera sees the model
            r = parity.compare(name, f, scene, f, scene)
            self.assertTrue(r.passes, r)
            shifted = Frame(np.roll(f.element, 1, axis=1), np.roll(f.depth, 1, axis=1))
            r2 = parity.compare(name, f, scene, shifted, scene)
            self.assertGreater(r2.same_element, 0.99, name)

    def test_a_wrong_element_fails(self):
        scene = _scene()
        f = Raycaster(scene).render(PerspectiveCamera.look_at((6, -7, 4), (2, 0, 1), 55.0, 64, 40))
        wrong = Frame(np.where(f.element >= 0, (f.element + 1) % 3, -1).astype(np.int32), f.depth)
        self.assertFalse(parity.compare("x", f, scene, wrong, scene).passes)

    def test_depth_off_by_a_centimetre_fails(self):
        scene = _scene()
        f = Raycaster(scene).render(PerspectiveCamera.look_at((6, -7, 4), (2, 0, 1), 55.0, 64, 40))
        r = parity.compare("x", f, scene, Frame(f.element, f.depth + 0.01), scene)
        self.assertLess(r.depth_agree, 0.5)
        self.assertFalse(r.passes)


class ParityCommand(unittest.TestCase):
    def test_paths_stay_inside_the_working_directory(self):
        import contextlib
        import io
        import tempfile

        from tools.survey.__main__ import main
        with tempfile.TemporaryDirectory() as tmp:
            for extra in (["--model", "../m.ifc"], ["--model", "m.ifc", "--cameras", "../c.json"],
                          ["--model", "m.ifc", "--out", "../r.json"]):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), mock.patch.object(parity, "run") as run:
                    code = main(["parity", "--workdir", tmp, *extra])
                self.assertEqual(code, 2, extra)
                self.assertIn("outside", buf.getvalue())
                run.assert_not_called()


@unittest.skipUnless(os.environ.get("LITE_STEP_TEST_DATUM") and os.environ.get("GODOT_BIN"),
                     "set LITE_STEP_TEST_DATUM (a Datum source) and GODOT_BIN to sense with Datum")
class RealDatum(unittest.TestCase):
    def test_datum_sensor_matches_the_ray_caster(self):
        """A compiled Lite-STEP model 3.6 km from the IFC origin (past the bundler's 1 km, so Datum subtracts an
        originOffset): every default camera agrees to the parity threshold. Not at UTM distances: the ray caster
        keeps float32 world coordinates, which resolve 0.5 m at 6000 km (Datum, offset first, does not)."""
        import tempfile

        from lite_step.compiler.executor import normalize_project_to_meters, validate_project_report
        from lite_step.ifc.generator import generate_ifc
        from lite_step.models import Box, Element as LsElement, Point, Project
        from lite_step.models.project import Storey

        proj = Project(name="sensor_parity")
        st = Storey(elevation=0)
        x0, y0 = 3_000_000, -2_000_000  # mm
        for name, cls, (a, b) in (("column", "IfcColumn", ((0, 0, 0), (400, 400, 3000))),
                                  ("wall", "IfcWall", ((1000, -2000, 0), (1300, 3000, 3000))),
                                  ("slab", "IfcSlab", ((-1000, -3000, -200), (4000, 4000, 0))),
                                  ("beam", "IfcBeam", ((-500, 200, 3000), (3000, 500, 3400)))):
            st.add(LsElement(ifc_class=cls, name=name).add(Box(start=Point(x=x0 + a[0], y=y0 + a[1], z=a[2]),
                                                               end=Point(x=x0 + b[0], y=y0 + b[1], z=b[2]))))
        proj.add_storey(st)
        self.assertEqual(validate_project_report(proj).errors, [])
        res = generate_ifc(normalize_project_to_meters(proj))
        self.assertTrue(res.success, res.error)
        with tempfile.TemporaryDirectory() as tmp:
            ifc = Path(tmp) / "m.ifc"
            ifc.write_text(res.ifc_content)
            r = parity.run(ifc, size=(320, 200), cache_dir=Path(tmp) / "cache",
                           source=Path(os.environ["LITE_STEP_TEST_DATUM"]), godot=Path(os.environ["GODOT_BIN"]))
        self.assertTrue(r["passes"], r)


if __name__ == "__main__":
    unittest.main()


class BundlePath(unittest.TestCase):
    """The bundler runs in the Datum source: the bundle's path must not depend on the caller's folder."""

    def test_a_relative_cache_is_made_absolute_before_the_bundler_runs(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ifc = tmp / "m.ifc"
            ifc.write_bytes(b"ISO-10303-21;")
            s = sensor.DatumSensor.__new__(sensor.DatumSensor)
            s.ifc, s.source = ifc, tmp / "datum-source"
            seen: list[list[str]] = []

            def fake_run(argv, cwd=None, **kw):
                seen.append(argv)
                out = Path(argv[argv.index("-o") + 1])
                self.assertTrue(out.is_absolute(), out)
                out.write_bytes(b"glb")
                out.with_suffix(".meta.json").write_text("{}", encoding="utf-8")
                return mock.Mock(returncode=0, stdout="")

            here = os.getcwd()
            os.chdir(tmp)
            try:
                with mock.patch.object(sensor.subprocess, "run", fake_run):
                    glb = s._bundle(Path("survey/.cache"))
            finally:
                os.chdir(here)
            self.assertTrue(glb.is_absolute() and glb.exists(), glb)
            self.assertEqual(len(seen), 1)
