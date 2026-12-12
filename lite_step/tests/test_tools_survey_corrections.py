"""A person's corrections from Datum (tools/survey/corrections.py) against the contract's own fixtures
(repo-files 1.7, copied to fixtures/corrections/)."""
import json
import tempfile
import unittest
from pathlib import Path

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
