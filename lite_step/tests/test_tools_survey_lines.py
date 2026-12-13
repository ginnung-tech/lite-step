"""A line in the factor graph (spec "Pixel evidence by source", A5): a drawn or traced stretch of outline whose
points share an offset. Judged by a truth the test knows: the part, the cameras and the exact outline."""
import unittest

import numpy as np

from tools.factorgraph import graph as G
from tools.factorgraph import se3
from tools.survey import parts
from tools.survey import sources as S

K = [[1400.0, 0.0, 800.0], [0.0, 1400.0, 500.0], [0.0, 0.0, 1.0]]
#: a gently bent body standing clear of the ground: every side of it is outline
BODY = np.array([-10.0, 0.0, 5.0, 0.0, 1.0, 6.0, 10.0, 0.0, 5.0, 2.0, 2.5])
CAMS = [(20, 70, 3.0), (110, 80, 12.0), (200, 75, 2.0), (290, 70, 18.0), (65, 90, 30.0)]


def _camera(az_deg, dist, height):
    a = np.radians(az_deg)
    c = np.array([dist * np.cos(a), dist * np.sin(a), height])
    return se3.look_at(c, np.array([0.0, 0.0, 5.0])), c


def _outline(R, c, rays):
    """The part's exact outline in a photo, in order round it: along ``rays`` rays from the middle ball's picture,
    where ``clearance`` crosses zero."""
    q = (BODY[3:6] - c) @ R
    o = q[:2] / q[2] * [K[0][0], K[1][1]] + [K[0][2], K[1][2]]
    a = np.linspace(0, 2 * np.pi, rays, endpoint=False)
    d = np.stack([np.cos(a), np.sin(a)], 1)
    lo, hi = np.zeros(rays), np.full(rays, 900.0)
    for _ in range(45):
        mid = (lo + hi) / 2
        out = parts.clearance(BODY, R, c, K, o + mid[:, None] * d) > 0
        hi, lo = np.where(out, mid, hi), np.where(out, lo, mid)
    return o + ((lo + hi) / 2)[:, None] * d


def _normals(R, c, pts):
    """The outline's outward normal at each point (the gradient of the clearance)."""
    g = np.stack([parts.clearance(BODY, R, c, K, pts + [h, 0]) - parts.clearance(BODY, R, c, K, pts - [h, 0])
                  for h in (0.5,)] + [parts.clearance(BODY, R, c, K, pts + [0, 0.5])
                                      - parts.clearance(BODY, R, c, K, pts - [0, 0.5])], 1)
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def _cal():
    """The shipped calibration with the person's bias at zero (the test's truth has none)."""
    import copy
    import json
    doc = json.loads(S.CALIBRATION.read_text(encoding="utf-8"))
    doc = copy.deepcopy(doc)
    for e in doc["sources"]["person"]["kinds"].values():
        e["biasPx"] = 0.0
    return S.check(doc)


def _graph(rays=360, shift=None, per_point=False, lines_per_photo=4):
    """The body, its cameras held, and every photo's outline as ``lines_per_photo`` person's lines. ``shift``:
    (photo, line, px) moves one whole line outward. ``per_point``: the same points as one ``part_outline`` factor
    per line, every point a row (the model before A5)."""
    cal = _cal()
    g = G.Graph()
    g.add_node(G.Node("body", "arc_part", [], {"v": BODY.tolist()}))
    moved = None
    for i, (az, dist, h) in enumerate(CAMS):
        R, c = _camera(az, dist, h)
        g.add_node(G.Node(f"cam{i}", "camera_pose", [], {"R": R.tolist(), "c": c.tolist()}))
        g.add_factor(G.Factor(f"hold{i}", "gauge_prior", [f"cam{i}"], {"R": R.tolist(), "c": c.tolist()},
                              [1e-6] * 3 + [1e-4] * 3, "test"))
        loop = _outline(R, c, rays)
        for j, pts in enumerate(np.array_split(loop, lines_per_photo)):
            if shift and shift[:2] == (i, j):
                moved = (i, pts.copy(), R, c)
                pts = pts + shift[2] * _normals(R, c, pts)
            lid = f"p{i}/L{j}"
            if per_point:
                g.add_factor(G.Factor(lid, "part_outline", ["body", f"cam{i}"], {"points": pts.tolist()},
                                      float(np.hypot(0.89, 0.90)), "test", K=K, kind="uncalibrated"))
            else:
                parts.add_line(g, id=lid, part="body", camera=f"cam{i}", K=K, points=pts, source="person",
                               kind="sky", trace_file=f"traces/photo-{i}.json", stretch=f"L{j}",
                               drawing=f"drawings/photo-{i}-outline.png", cal=cal)
    return g, moved


class Thinning(unittest.TestCase):
    def test_a_line_gives_one_row_per_correlation_length_and_never_fewer_than_two(self):
        line = np.c_[np.linspace(0, 200, 101), np.zeros(101)]
        self.assertEqual(len(parts.thin(line, 40)), 5)
        self.assertEqual(len(parts.thin(line, 20)), 10)
        self.assertEqual(len(parts.thin(line[:30], 40)), 2, "58 px: shorter than two lengths, two rows")
        np.testing.assert_allclose(parts.thin(line, 40)[:, 0], [20, 60, 100, 140, 180])
        dense = np.c_[np.linspace(0, 200, 401), np.zeros(401)]
        np.testing.assert_allclose(parts.thin(dense, 40), parts.thin(line, 40), err_msg="the count changes nothing")


class LineInTheGraph(unittest.TestCase):
    def test_a_line_carries_its_source_its_kind_and_where_it_came_from(self):
        g, _ = _graph(rays=120, lines_per_photo=2)
        f = next(x for x in g.factors if x.type == "outline_line")
        pr = next(x for x in g.factors if x.type == "line_offset_prior")
        self.assertEqual(f.derived_from, ["traces/photo-0.json", "L0", "drawings/photo-0-outline.png"])
        self.assertEqual(pr.derived_from, f.derived_from)
        self.assertEqual((f.kind, pr.kind), ("uncalibrated", "prior"), "a provisional person is not calibrated")
        self.assertEqual((f.sigma, pr.sigma), (0.90, 0.89))
        self.assertEqual(f.kernel, "huber")
        sol = G.solve(g)
        row = next(r for r in sol.residuals if r["id"] == f.id)
        self.assertEqual(len(row["groups"]), 1, "the rows of a line are one group: gated as one")

    def test_a_whole_line_shifted_2_px_is_taken_up_by_its_offset_and_the_shape_does_not_move(self):
        def solve(shift, per_point=False):
            g, moved = _graph(shift=shift, per_point=per_point)
            return G.solve(g, marquardt=True), moved
        for per_point in (False, True):
            clean = solve(None, per_point)[0]
            C = np.asarray(clean.covariance["body"])
            sol, (i, true_pts, R, c) = solve((1, 1, 2.0), per_point)
            fit = np.asarray(sol.estimates["body"]["v"])
            d = fit - BODY
            # how far the shape moved, in its own stated uncertainty, and in pixels where the line was
            d2 = float(d @ np.linalg.solve(C, d))     # squared, in the shape's own covariance
            moved = float(np.abs(parts.clearance(fit, R, c, K, true_pts)).max())
            if not per_point:
                off = float(sol.estimates[f"p{i}/L1/offset"]["v"][0])
                others = [abs(float(sol.estimates[n]["v"][0])) for n in sol.estimates
                          if n.endswith("/offset") and n != f"p{i}/L1/offset"]
                self.assertGreater(off, 1.3, f"the line's offset takes the shift up ({off:.2f} px)")
                self.assertLess(max(others), 0.2 * off, "no other line takes it")
                self.assertLess(d2, 1.0, f"the shape stays within its own sigma (squared distance {d2:.2f})")
                self.assertLess(moved, 0.35, f"its outline there moves {moved:.2f} px")
                line_moved = moved
            else:   # the same points as independent rows with no offset: the model before A5
                self.assertGreater(d2, 10.0, f"the shape is pulled far beyond what it claims ({d2:.1f})")
                self.assertGreater(moved, 1.5 * line_moved, f"and follows the line further ({moved:.2f} px)")

    def test_doubling_a_lines_point_count_does_not_shrink_the_shapes_covariance(self):
        def spread(rays, per_point=False):
            sol = G.solve(_graph(rays=rays, per_point=per_point)[0])
            return float(np.trace(np.asarray(sol.covariance["body"])))
        one, two = spread(360), spread(720)
        self.assertGreater(two / one, 0.9, f"the covariance holds ({one:.3g} -> {two:.3g})")
        p1, p2 = spread(360, True), spread(720, True)
        self.assertLess(p2 / p1, 0.7, "counted as independent points, twice the points shrink it: the old fault")

    def test_snapped_stretches_go_through_the_same_model_with_the_snaps_figures(self):
        R, c = _camera(*CAMS[0])
        loop = _outline(R, c, 360)
        rows = [{"owner": "b", "kind": "sky", "stretchId": "s1", "found": p.tolist(), "inGraph": True,
                 "measuredBy": "snap", "sigmaPx": 2.5} for p in loop[:90]]
        rows += [{"owner": "b", "kind": "shadow", "stretchId": "s2", "found": p.tolist(), "inGraph": True,
                  "measuredBy": "person", "sigmaPx": 1.26} for p in loop[90:180]]
        rows += [{"owner": "b", "kind": "sky", "stretchId": "s3", "found": (p + [300, 0]).tolist(), "inGraph": True,
                  "measuredBy": "agent", "sigmaPx": 3.6} for p in loop[180:270]]
        rows += [{"owner": "b", "kind": "sky", "stretchId": "s4", "found": p.tolist(), "inGraph": False,
                  "measuredBy": None, "sigmaPx": None} for p in loop[270:]]
        sn = {"photo": "photo-01", "points": rows, "stretches": [{"id": "s2", "drawing": "d.png"}]}
        g = G.Graph()
        g.add_node(G.Node("body", "arc_part", [], {"v": BODY.tolist()}))
        g.add_node(G.Node("cam", "camera_pose", [], {"R": R.tolist(), "c": c.tolist()}))
        out = parts.add_snapped(g, sn, parts={"b": "body"}, camera="cam", K=K, trace_file="traces/photo-01.json",
                                far_px={"drawn": 40.0, "snapped": 26.0})
        self.assertEqual([x["stretch"] for x in out["lines"]], ["s1", "s2"])
        self.assertEqual(out["unused"][0]["ref"], "s3")
        self.assertEqual(out["unused"][0]["why"], "far from every part")
        self.assertGreater(out["unused"][0]["distancePx"], 100)
        f = {x.id: x for x in g.factors}
        snap_line = f["photo-01/s1"]
        self.assertEqual((snap_line.sigma, snap_line.measurement["source"]), (2.5, "snap"))
        n = out["lines"][0]
        L = float(np.linalg.norm(np.diff(loop[:90], axis=0), axis=1).sum())
        snap_len = S.entry("snap", "sky")["correlationPx"]       # the snap's own, measured per kind
        self.assertEqual(n["rowsAfter"], max(2, int(L // snap_len)), "snapped points: one row per its length")
        self.assertEqual(out["lines"][1]["rowsAfter"], max(2, int(float(np.linalg.norm(
            np.diff(loop[90:180], axis=0), axis=1).sum()) // 40)), "a person's line: one row per 40 px")
        self.assertIn("d.png", f["photo-01/s2"].derived_from)

    def test_the_agents_sigma_table_goes_into_the_factors_with_its_reason_and_back_into_the_result(self):
        R, c = _camera(*CAMS[0])
        loop = _outline(R, c, 360)
        rows = [{"owner": "b", "kind": "shadow", "stretchId": "s1", "found": p.tolist(), "inGraph": True,
                 "measuredBy": "agent", "sigmaPx": 3.6} for p in loop[:90]]
        rows += [{"owner": "b", "kind": "sky", "stretchId": "s2", "found": p.tolist(), "inGraph": True,
                  "measuredBy": "agent", "sigmaPx": 3.6} for p in loop[90:180]]
        sn = {"photo": "photo-01", "points": rows, "stretches": []}
        why = "the shadow's edge is soft on these photos"
        table = [{"source": "agent", "kind": "shadow", "sigmaLinePx": 4.0, "sigmaPointPx": 5.0, "from": "agent",
                  "reason": why}]

        def build(tab):
            g = G.Graph()
            g.add_node(G.Node("body", "arc_part", [], {"v": BODY.tolist()}))
            g.add_node(G.Node("cam", "camera_pose", [], {"R": R.tolist(), "c": c.tolist()}))
            return g, parts.add_snapped(g, sn, parts={"b": "body"}, camera="cam", K=K, trace_file="t.json",
                                        sigmas=tab)
        g, out = build(table)
        f = {x.id: x for x in g.factors}
        line, prior = f["photo-01/s1"], f["photo-01/s1/prior"]
        self.assertEqual((line.sigma, prior.sigma), (5.0, 4.0))
        self.assertEqual((line.measurement["sigmaFrom"], line.measurement["sigmaReason"]), ("agent", why))
        self.assertEqual((prior.measurement["sigmaFrom"], prior.measurement["sigmaReason"]), ("agent", why))
        self.assertEqual(line.kind, "uncalibrated")
        default = f["photo-01/s2"]
        self.assertEqual((default.measurement["sigmaFrom"], "sigmaReason" in default.measurement),
                         ("calibration", False), "a kind the table does not name keeps its default")
        self.assertEqual(default.sigma, S.entry("agent", "sky")["sigmaPointPx"])
        self.assertEqual([x["sigma"]["from"] for x in out["lines"]], ["agent", "calibration"])
        self.assertEqual(out["lines"][0]["sigma"]["reason"], why)
        with self.assertRaisesRegex(ValueError, "reason"):
            build([{**table[0], "reason": ""}])
        with self.assertRaisesRegex(ValueError, "at or below a person's"):
            build([{**table[0], "sigmaPointPx": S.entry("person", "shadow")["sigmaPointPx"]}])

    def test_a_typed_point_enters_as_a_reprojection_with_its_sources_point_sigma(self):
        g = G.Graph()
        R, c = _camera(*CAMS[0])
        g.add_node(G.Node("cam", "camera_pose", [], {"R": R.tolist(), "c": c.tolist()}))
        g.add_node(G.Node("tip", "tie_point", [], {"p": [10.0, 0.0, 5.0]}))
        f = parts.add_point(g, {"id": "head-tip", "kind": "tip", "px": [812.0, 540.0], "source": "agent"},
                            camera="cam", point="tip", K=K, trace_file="traces/photo-01.json")
        self.assertEqual((f.type, f.kind, f.sigma), ("reprojection", "uncalibrated", 3.0))
        self.assertEqual(f.derived_from, ["traces/photo-01.json", "head-tip"])


if __name__ == "__main__":
    unittest.main()
