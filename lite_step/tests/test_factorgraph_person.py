"""A person's marks in the factor graph (tools/factorgraph/person.py): the case of a blind run, replayed.

A detector put a hump's edge on a stripe inside it, in two of three photos. The person clicked the true crest
in those two. Left in the graph, the wrong rows outvote the clicks; set aside, the crest comes up, and a
second part that nobody marked stays where it was."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np

try:
    import scipy  # noqa: F401
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

if HAVE:
    from tools.factorgraph import graph as G
    from tools.factorgraph import person
    from tools.survey import parts
    _spec = importlib.util.spec_from_file_location("parts_cases", Path(__file__).with_name("test_tools_survey_parts.py"))
    T = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(T)

CAMS = ((20, 180, 1.7), (140, 230, 60.0), (-95, 150, 1.7))
WRONG = (0, 1)                                                # the photos where the detector took a stripe


def _top(part) -> float:
    P, r = parts.balls(part)
    return float((P[:, 2] + r).max())


def _graph(marks: bool, aside: bool):
    hump, tail = T.BACK, T.BACK + np.array([60.0, 5, 0, 60, 5, 0, 60, 5, 0, -1.5, -2.5])
    seen_low = hump - np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0.9, 0.9])     # what the detector saw of the hump
    start = {"hump": seen_low, "tail": tail + 0.3}
    dirs, fine = parts.directions(16), parts.directions(48)
    g = G.Graph()
    for name, v in start.items():
        g.add_node(G.Node(name, "arc_part", [], {"v": v.tolist()}))
        g.add_factor(G.Factor(f"tame-{name}", "part_prior", [name], {"value": v.tolist()}, [15.0] * 9 + [5.0] * 2, "test"))
    made = []
    for i, (az, dist, h) in enumerate(CAMS):
        R, c = T._camera(az, dist, h, target=(35.0, 0.0, 4.0))
        g.add_node(G.Node(f"cam{i}", "camera_pose", [], {"R": R.tolist(), "c": c.tolist()}))
        g.add_factor(G.Factor(f"hold{i}", "gauge_prior", [f"cam{i}"], {"R": R.tolist(), "c": c.tolist()},
                              [1e-5] * 3 + [1e-3] * 3, "test"))
        for name, shown in (("hump", seen_low if i in WRONG else hump), ("tail", tail)):
            pix = T._picture(shown, R, c, n=20000, seed=i)
            g.add_factor(G.Factor(f"reach-{name}-{i}", "part_support", [name, f"cam{i}"],
                                  {"dirs": dirs.tolist(), "reach": parts.observed_support(pix, dirs).tolist()},
                                  1.0, "detector", K=T.K, kind="uncalibrated"))
            g.add_factor(G.Factor(f"outline-{name}-{i}", "part_outline", [name, f"cam{i}"],
                                  {"points": pix[(pix @ fine.T).argmax(axis=0)].tolist()}, 0.5, "detector",
                                  K=T.K, kind="uncalibrated", kernel="huber"))
        if marks and i in WRONG:                                 # three clicks on the true crest
            true = T._picture(hump, R, c, n=20000, seed=100 + i)
            up = np.array([[np.sin(a), -np.cos(a)] for a in np.radians((-25.0, 0.0, 25.0))])
            clicks = true[(true @ up.T).argmax(axis=0)]
            who = person.owner(g, f"cam{i}", T.K, clicks[1])
            assert who[0]["part"] == "hump" and who[0]["clear"], who
            m = person.mark(g, id=f"mark-{i}", part=who[0]["part"], camera=f"cam{i}", K=T.K, points=clicks, sigma=2.0,
                            source="person: a click in Datum", correction=f"c-{i}")
            if aside:
                made += person.set_aside(g, m.id)
    return g, hump, tail, made


@unittest.skipUnless(HAVE, "needs scipy")
class Marks(unittest.TestCase):
    def test_marks_outvoted_until_what_they_contradict_is_set_aside_and_the_other_part_stays(self):
        g0, hump, _, _ = _graph(marks=False, aside=False)
        before = G.solve(g0, marquardt=True)
        low = _top(np.asarray(before.estimates["hump"]["v"]))
        self.assertGreater(_top(hump) - low, 0.7, "the detector's hump is low")

        g1, *_ = _graph(marks=True, aside=False)
        outvoted = _top(np.asarray(G.solve(g1, marquardt=True).estimates["hump"]["v"]))
        self.assertGreater(_top(hump) - outvoted, 0.5, "left in, the wrong rows hold the hump down")

        g2, _, _, made = _graph(marks=True, aside=True)
        self.assertTrue(made and all(m["setAside"] > 0 for m in made))
        self.assertFalse(any("tail" in m["factor"] for m in made), "nothing of the other part is set aside")
        self.assertFalse(any(m["factor"].endswith("-2") for m in made), "nor of the photo the detector got right")
        after = G.solve(g2, marquardt=True)
        self.assertLess(abs(_top(hump) - _top(np.asarray(after.estimates["hump"]["v"]))), 0.3, "the crest is up")
        moved = np.abs(np.asarray(after.estimates["tail"]["v"]) - np.asarray(before.estimates["tail"]["v"]))
        # within what its own evidence measures it to: a number the photos barely see (its sigma 0.25 m) may settle
        # anywhere in that, a well-measured one by no more than 5 cm
        sigma = np.sqrt(np.diag(np.asarray(before.covariance["tail"])))
        idx = [2, 5, 9, 10]
        self.assertTrue(np.all(moved[idx] < np.maximum(0.05, sigma[idx])),
                        f"the part nobody marked stays: moved {moved[idx]}, sigma {sigma[idx]}")
        aside = [f for f in g2.factors if "~set-aside:" in f.id]
        self.assertTrue(aside and not any(f.enabled for f in aside), "what was set aside stays on record, off")

        ch = person.changes(before.residuals, after.residuals)
        # what got worse is the rest of the detector's hump in the marked photos (its sides are still the
        # stripe's): the mark's own part, named, and nothing of the part nobody marked
        self.assertTrue(ch["worse"] and all(r["nodes"][0] == "hump" and r["nodes"][1] != "cam2" for r in ch["worse"]), ch["worse"])
        self.assertFalse(any(r["nodes"][0] == "tail" for r in ch["worse"]))
        self.assertEqual(sorted(ch["added"]), ["mark-0", "mark-1"])
        for i in WRONG:
            row = next(r for r in after.residuals if r["id"] == f"mark-{i}")
            self.assertLess(row["chi2"] / row["dof"], 4.0, "the marks are met")

    def test_a_change_that_spoils_another_part_is_named(self):
        def rows(a, b):
            return [{"id": f"outline-{n}-0", "type": "part_outline", "nodes": [n, "cam0"], "enabled": True, "chi2": c, "dof": 10}
                    for n, c in (("hump", a), ("tail", b))]
        ch = person.changes(rows(90.0, 8.0), rows(9.0, 40.0))
        self.assertFalse(ch["ok"])
        self.assertEqual([r["id"] for r in ch["worse"]], ["outline-tail-0"])
        self.assertEqual([r["id"] for r in ch["better"]], ["outline-hump-0"])


if __name__ == "__main__":
    unittest.main()
