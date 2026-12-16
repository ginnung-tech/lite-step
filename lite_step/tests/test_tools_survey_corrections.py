"""A person's corrections from Datum (tools/survey/corrections.py) against the contract's own fixtures
(repo-files 1.10, correction 1.8, copied to fixtures/corrections/)."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.survey import corrections as C

FIX = Path(__file__).parent / "fixtures" / "corrections"


class Corrections(unittest.TestCase):
    def test_the_contracts_valid_files_are_read(self):
        files = sorted((FIX / "valid").glob("*.json"))
        self.assertGreaterEqual(len(files), 4)
        for f in files:
            doc = json.loads(f.read_text(encoding="utf-8"))
            C.check(doc)

    def test_the_contracts_invalid_files_are_refused_where_the_contract_says(self):
        expected = json.loads((FIX / "expected.json").read_text(encoding="utf-8"))
        for group in ("invalid", "reader"):
            self.assertGreaterEqual(len(expected[group]), 4)
            for name, at in expected[group].items():
                doc = json.loads((FIX / group / name).read_text(encoding="utf-8"))
                with self.assertRaises(C.Refused, msg=name) as e:
                    C.check(doc)
                self.assertIn(e.exception.at, at if isinstance(at, list) else [at], f"{name}: {e.exception}")

    def test_camera_from_is_the_solves_solution_ref_as_written(self):
        doc = json.loads((FIX / "valid" / "from-a-fisheye-path.json").read_text(encoding="utf-8"))
        doc["camera"]["from"] = {"round": "round-3", "solveVersion": 0, "candidate": "c-5b07d4"}
        C.check(doc)
        doc["camera"]["from"]["round"] = 3
        with self.assertRaises(C.Refused) as e:
            C.check(doc)
        self.assertEqual(e.exception.at, "camera.from.round")

    def test_listed_traced_and_marked_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / C.FOLDER
            folder.mkdir(parents=True)
            for f in (FIX / "valid").glob("*.json"):
                doc = json.loads(f.read_text(encoding="utf-8"))
                if doc["status"] == "used":                      # the fixture shares the photo's id: an hour earlier
                    doc["id"], doc["at"] = "20261212T141500Z-photo-07", "2026-12-12T14:15:00Z"
                (folder / f"{doc['id']}.json").write_text(json.dumps(doc), encoding="utf-8")
            (folder / "20261212T151500Z-photo-07.png").write_bytes(b"png")
            (folder / "20261212T160000Z-broken.json").write_text("{\"schema\": \"correction/1\"}", encoding="utf-8")
            out = C.listing(tmp)
            self.assertEqual([r["file"] for r in out["refused"]], [f"{C.FOLDER}/20261212T160000Z-broken.json"])
            ids = {r["id"]: r for r in out["corrections"]}
            self.assertTrue(all(r["status"] == "new" for r in ids.values()), "a used one is not listed")
            self.assertLess(len(ids), len(C.listing(tmp, every=True)["corrections"]))
            photo = ids["20261212T151500Z-photo-07"]
            self.assertEqual(photo["on"], {"photo": "photo-07", "layer": "photos"})
            self.assertEqual(photo["comment"], "the top outline needs to be raised")
            self.assertEqual(photo["points"][0]["on"], "roof:shell")
            self.assertIsNone(photo["points"][1]["on"])
            self.assertEqual(photo["asSeen"], f"{C.FOLDER}/20261212T151500Z-photo-07.png")
            self.assertIsNone(photo["modelChanged"], "no git clone: not known")

            part = C.as_trace(tmp, photo["id"], "roof", "sky")
            self.assertEqual(part["photo"], "photo-07")
            st = part["part"]["stretches"][0]
            self.assertEqual((st["source"], st["kind"], st["points"][0]), ("person", "sky", [412.5, 96.0]))
            screen = next(r for r in ids.values() if "screen" in r["on"])
            with self.assertRaises(ValueError):
                C.as_trace(tmp, screen["id"], "roof", "sky")     # a picture of the model is no trace
            with self.assertRaises(ValueError):
                C.as_trace(tmp, photo["id"], "roof", "edge")     # not a kind

            self.assertEqual(C.use(tmp, photo["id"], 3)["round"], 3)
            self.assertNotIn(photo["id"], [r["id"] for r in C.listing(tmp)["corrections"]])
            self.assertEqual(C.read(folder / f"{photo['id']}.json")["status"], "used")

    def test_corrections_in_a_deck_under_the_working_folder_are_pointed_to(self):
        """Datum saves into the project it has open: a deck inside the working folder. From the working folder
        the listing is empty, and must say where the corrections are."""
        with tempfile.TemporaryDirectory() as tmp:
            deck = Path(tmp) / "handoff" / "L7" / "deck"
            (deck / C.FOLDER).mkdir(parents=True)
            docs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((FIX / "valid").glob("*.json"))]
            new = [d for d in docs if d["status"] == "new"]
            for d in new:
                (deck / C.FOLDER / f"{d['id']}.json").write_text(json.dumps(d), encoding="utf-8")
            self.assertEqual(C.listing(tmp)["corrections"], [])
            self.assertEqual(C.elsewhere(tmp), [{"workdir": "handoff/L7/deck", "new": len(new), "used": 0, "refused": 0}])
            self.assertEqual(len(C.listing(deck)["corrections"]), len(new))
            self.assertEqual(C.elsewhere(deck), [])
            (Path(tmp) / ".git" / "x" / C.FOLDER).mkdir(parents=True)
            (Path(tmp) / ".git" / "x" / C.FOLDER / "a.json").write_text("{}", encoding="utf-8")
            self.assertEqual(len(C.elsewhere(tmp)), 1)


if __name__ == "__main__":
    unittest.main()


def _rz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


class Correction18(unittest.TestCase):
    """Correction 1.8: the click's covariance, the places where the camera stood, the point on a path."""

    def _doc(self, name):
        return C.check(json.loads((FIX / "valid" / name).read_text(encoding="utf-8")))

    def test_a_point_carries_its_covariance_only_with_the_views_mapping(self):
        plan = self._doc("from-a-plan.json")
        near, far = (C.point_cov(p) for p in plan["points"])
        self.assertAlmostEqual(near[0][0], (0.5 * 0.15625) ** 2)      # zoomed in 8x: a sixty-fourth of the area
        self.assertAlmostEqual(far[0][0], (0.5 * 1.25) ** 2)
        self.assertEqual(near[0][1], 0.0)
        fish = self._doc("from-a-fisheye-path.json")["points"][0]
        J = np.asarray(fish["screenToPicture"])
        cov = np.asarray(C.point_cov(fish))
        np.testing.assert_allclose(cov, 0.25 * J @ J.T)
        self.assertNotEqual(cov[0][1], 0.0, "a remapped view's sigma leans")
        photo = self._doc("from-a-photo.json")["points"][0]
        self.assertIsNone(C.point_cov(photo), "a 1.7 file says nothing of its view's scale")
        self.assertIsNone(C.point_cov({**photo, "zoom": 8}), "the zoom alone gives no sigma")

    def test_a_place_bounds_the_cameras_centre_and_reads_through_the_staged_factor(self):
        from tools.factorgraph import staged
        plan = self._doc("from-a-plan.json")
        (f,) = C.place_factors(plan, "cam/plan-01")
        m = f["measurement"]
        self.assertEqual((f["type"], f["nodes"], m["shape"]), ("place_region", ["cam/plan-01"], "polygon"))
        self.assertTrue(m["provenance"].startswith("person:"))
        self.assertIn("slab:terrace", f["source"])
        on = staged.region_rows(m, [2.1, -3.4, 1.6])                  # standing on the terrace, eye height
        self.assertEqual(on.tolist(), [0.0, 0.0])
        off = staged.region_rows(m, [6.1, -3.4, 5.0])                 # 3 m past the square, 2 m over the band
        self.assertAlmostEqual(off[0], 3.0, places=6)
        self.assertAlmostEqual(off[1], 2.0, places=6)
        self.assertEqual(C.place_factors(self._doc("from-a-photo.json"), "cam/x"), [])

    def test_the_point_on_a_path_lies_between_its_samples_in_log_f(self):
        cand = {"id": "path:4f2a9c", "path": {"samples": [
            {"focalPx": 1000.0, "R": _rz(40).tolist(), "centreM": [0.0, -40.0, 2.0], "cost": 3.0},
            {"focalPx": 500.0, "R": _rz(0).tolist(), "centreM": [0.0, -20.0, 2.0], "cost": 1.0},
            {"focalPx": 2000.0, "R": _rz(80).tolist(), "centreM": [0.0, -80.0, 2.0], "cost": 9.0}]}}
        mid = C.path_point(cand, 707.1067811865476)                   # halfway between 500 and 1000 in log f
        self.assertEqual(mid["between"], [500.0, 1000.0])
        self.assertAlmostEqual(mid["t"], 0.5, places=9)
        np.testing.assert_allclose(mid["centreM"], [0.0, -30.0, 2.0], atol=1e-9)
        np.testing.assert_allclose(mid["R"], _rz(20), atol=1e-9)
        end = C.path_point(cand, 2000.0)
        np.testing.assert_allclose(end["R"], _rz(80), atol=1e-9)
        for f in (499.0, 2001.0):
            with self.assertRaises(ValueError):
                C.path_point(cand, f)                                 # past its ends the path says nothing
        with self.assertRaises(ValueError):
            C.path_point({"id": "pose:1"}, 700.0)

    def test_a_18_file_is_listed_with_its_camera_places_and_sigmas(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / C.FOLDER
            folder.mkdir(parents=True)
            for name in ("from-a-plan.json", "from-a-fisheye-path.json", "from-a-photo.json"):
                doc = json.loads((FIX / "valid" / name).read_text(encoding="utf-8"))
                (folder / f"{doc['id']}.json").write_text(json.dumps(doc), encoding="utf-8")
            out = C.listing(tmp)
            self.assertEqual(out["refused"], [])
            rows = {r["id"]: r for r in out["corrections"]}
            plan = rows["20261216T101500Z-plan-01"]
            self.assertEqual(plan["camera"], {"kind": "orthographic", "viewToWorldScale": 30.0})
            self.assertEqual(plan["places"][0]["on"], "slab:terrace")
            self.assertEqual(plan["points"][0]["zoom"], 8)
            self.assertIsNotNone(plan["points"][0]["covPx"])
            fish = rows["20261216T102000Z-video-0412"]
            self.assertEqual(fish["camera"]["pathFocalPx"], 612.5)
            self.assertEqual(fish["camera"]["from"]["candidate"], "path:4f2a9c")
            photo = rows["20261212T151500Z-photo-07"]
            self.assertIsNone(photo["points"][0]["covPx"])
            self.assertNotIn("places", photo)


class PathRoundTrip(unittest.TestCase):
    """A correction made on a path camera in Datum (native-control 0.52) is read back by lite-step as a point on the
    path. ``datum-path/`` is a pair Datum's engine test wrote (GINNUNG_KEEP_CORRECTION, run_tests.gd
    test_correction_path_slider_keeps_the_model_on_the_picture): the survey's cameras.json it was made on, and
    the correction it wrote."""

    def setUp(self):
        d = FIX / "datum-path"
        self.cameras = json.loads((d / "cameras.json").read_text(encoding="utf-8"))
        self.doc = C.check(json.loads((d / "correction.json").read_text(encoding="utf-8")))

    def test_datums_path_correction_is_a_point_on_the_path(self):
        cam = self.doc["camera"]
        got = C.on_path(self.doc, self.cameras)
        self.assertEqual((got["source"], got["candidate"]), (self.doc["frame"]["frame"], cam["from"]["candidate"]))
        self.assertEqual(got["focalPx"], cam["pathFocalPx"])
        self.assertLess(got["offM"], 1e-3, "Datum's camera stands at path_point's place")
        self.assertLess(got["turnRad"], 1e-5, "and looks its way")
        f = [s["focalPx"] for s in next(k for c in self.cameras["cameras"] if c.get("method") == "solve"
                                        for k in c["solution"]["candidates"] if k["id"] == got["candidate"])["path"]["samples"]]
        self.assertTrue(f[0] < got["focalPx"] < f[-1], "inside the path, between two samples")

    def test_a_camera_off_its_path_or_a_solve_not_there_is_refused(self):
        moved = json.loads(json.dumps(self.doc))
        moved["camera"]["viewPoint"][0] += 0.1
        with self.assertRaises(C.Refused) as e:
            C.on_path(moved, self.cameras)
        self.assertEqual(e.exception.at, "camera.viewPoint")
        other = json.loads(json.dumps(self.doc))
        other["camera"]["from"]["solveVersion"] += 1
        with self.assertRaises(C.Refused) as e:
            C.on_path(other, self.cameras)
        self.assertEqual(e.exception.at, "camera.from")
        past = json.loads(json.dumps(self.doc))
        past["camera"]["pathFocalPx"] = 1e9
        with self.assertRaises(C.Refused) as e:
            C.on_path(past, self.cameras)
        self.assertEqual(e.exception.at, "camera.pathFocalPx")
