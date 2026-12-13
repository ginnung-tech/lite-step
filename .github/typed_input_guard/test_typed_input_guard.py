"""Tests for the typed-input guard (spec D2: typed input goes in a record, never in code).

    python -m unittest discover -s .github/typed_input_guard -v

Stdlib only. Each refused sample is the shape a run's front-end really took (run 4: a table of corner labels per
photo indexed by the photo's number, branches on the photo's number, a pixel beside a photo's id); each allowed
sample is what a tool may do with photos without knowing which one it is."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import typed_input_guard as g  # noqa: E402

REFUSED = {
    "a pixel beside a photo id, in a dict": '''
        SEEDS = {"photo-03": [412.5, 96.0], "photo-04": [380.0, 101.5]}
    ''',
    "a pixel beside a photo id, in a list": '''
        SPLIT = [("photo-02", 640, 312), ("photo-05", 118, 400)]
    ''',
    "a render's camera id beside a pixel": '''
        def anchor():
            return {"C1-s3-02": (612.0, 233.0)}
    ''',
    "a branch on a photo's id": '''
        def mask(pid, img):
            if pid == "photo-04":
                return img < 65
            return img < 80
    ''',
    "a branch on a photo's number from enumerate": '''
        def front(ev):
            for i, ph in enumerate(ev["photos"], 1):
                if i in (2, 6, 9):
                    sigma = 2.4
    ''',
    "a branch on a photo's number that indexes the photos": '''
        def blobs(E, i):
            im = read(E["photos"][i - 1]["image"])
            if i == 2:
                im = im[100:]
            return im
    ''',
    "a per-photo label table, the number passed down": '''
        LABELS = ["AD-Hh-da", "ADdab-fF-B", "AafF-B"]

        def refine(mask, i):
            return LABELS[i]

        def main(ev):
            for i, ph in enumerate(ev["photos"]):
                refine(None, i)
    ''',
    "a branch inside a helper the photo's number flows into": '''
        def blobs(i):
            return E["photos"][i - 1]

        def front(groups):
            for i, ids in enumerate(groups, 1):
                blobs(i)
                if i == 10:
                    ids = ids[:3]
    ''',
    "an inline per-photo table": '''
        def front(E):
            for i, ph in enumerate(E["photos"], 1):
                j = [3, None, None, 0][i - 1]
    ''',
    "a number named for the photo": '''
        def pick(photo_no, x):
            return x * 2 if photo_no == 7 else x
    ''',
}

ALLOWED = {
    "every photo alike": '''
        def run(ev):
            for i, ph in enumerate(ev["photos"]):
                print(i, ph["id"])
                if ph["size"][0] > 2000:
                    scale = 0.5
    ''',
    "a photo id with no pixel, from data": '''
        def name(n):
            return f"photo-{n:02d}"
    ''',
    "pixels with no photo": '''
        K = [[1400.0, 0.0, 800.0], [0.0, 1400.0, 500.0], [0.0, 0.0, 1.0]]
    ''',
    "a loop counter that counts no photos": '''
        def walk(points):
            for i, p in enumerate(points):
                if i == 0:
                    continue
    ''',
    "a finding the author must keep, with its reason": '''
        SEEDS = {"photo-03": [412.5, 96.0]}  # typed-input: ok a test fixture of the guard itself
    ''',
}


def _check(src: str) -> list:
    return g.check_source(textwrap.dedent(src))


class Guard(unittest.TestCase):
    def test_every_planted_shape_is_refused(self):
        for name, src in REFUSED.items():
            with self.subTest(name):
                self.assertTrue(_check(src), f"not found: {name}")

    def test_what_a_tool_may_do_with_photos_passes(self):
        for name, src in ALLOWED.items():
            with self.subTest(name):
                self.assertEqual(_check(src), [], name)

    def test_the_finding_names_the_line_and_the_kind(self):
        found = _check(REFUSED["a branch on a photo's number from enumerate"])
        self.assertEqual([(line, kind) for line, kind, _ in found], [(4, "branch on a photo's number")])
        found = _check(REFUSED["a per-photo label table, the number passed down"])
        self.assertIn("per-photo table", [k for _, k, _ in found])

    def test_the_command_fails_on_a_planted_file_and_passes_on_a_clean_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad, good = Path(tmp) / "front.py", Path(tmp) / "tool.py"
            bad.write_text(textwrap.dedent(REFUSED["a branch on a photo's id"]), encoding="utf-8")
            good.write_text(textwrap.dedent(ALLOWED["every photo alike"]), encoding="utf-8")
            script = str(Path(g.__file__))
            r = subprocess.run([sys.executable, script, str(bad), str(good)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 1, r.stdout)
            self.assertIn("front.py:3: branch on a photo", r.stdout)
            r = subprocess.run([sys.executable, script, str(good)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout)

    def test_the_tools_tree_is_clean(self):
        self.assertEqual(g.main([]), 0)


if __name__ == "__main__":
    unittest.main()
