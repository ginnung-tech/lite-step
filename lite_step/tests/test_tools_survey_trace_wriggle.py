"""The trace-and-wriggle flow for curved bodies (tools/survey: tube, trace, person, hull, wriggle) and the photo
gate's outline measure. Synthetic scenes only: each test builds what it measures, so a wrong formula fails."""
import math
import unittest

import cv2
import numpy as np

from tools.survey import hull, person, trace, wriggle
from tools.survey.overlay import outline_agreement
from tools.survey.tube import Tube, project


def look(eye, target, f=1000.0, size=(1280, 960)):
    """(K, R world-to-camera OpenCV, C) for a camera at ``eye`` looking at ``target``, Z up."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])   # corner convention
    return K, np.stack([right, down, fwd]), eye


def arch(height=6.0, radius=3.0):
    """A tube that rises out of the ground, arches and goes back in (along X)."""
    x = np.linspace(-40, 40, 11)
    z = -radius - 1 + (height + radius + 1) * np.sin(np.pi * (x + 40) / 80) ** 2
    return Tube(np.c_[x, 0.3 * np.sin(x / 13), z], [radius, radius * 1.2, radius], ("round", "round"))


class TubeOutline(unittest.TestCase):
    def test_a_straight_tube_seen_square_on_has_its_outline_where_the_tangent_rays_graze_it(self):
        r, D, f = 2.0, 50.0, 1000.0
        t = Tube(np.c_[np.linspace(-20, 20, 5), np.zeros(5), np.full(5, 10.0)], [r, r], ("open", "open"))
        K, R, C = look([0, -D, 10], [0, 0, 10], f)
        sil = t.silhouette(K, R, C, ground=False)
        mid = sil["visible"] & (np.abs(sil["world"][:, 0]) < 5) & (sil["branch"] < 2)
        v = np.sort(np.abs(sil["px"][mid, 1] - K[1, 2]))
        want = f * r / math.sqrt(D * D - r * r)       # the grazing ray's angle is asin(r / D)
        self.assertGreater(len(v), 10)
        self.assertLess(float(np.max(np.abs(v - want))), 0.05, "the outline lies where the line of sight grazes")
        n = sil["normal"][mid]
        self.assertTrue(np.all(np.abs(n[:, 1]) > 0.99), "normals point across the outline")

    def test_what_is_under_the_ground_or_behind_the_body_is_hidden_and_the_ground_contact_lies_on_the_ground(self):
        t = arch()
        K, R, C = look([0, -120, 1.6], [0, 0, 2])
        sil = t.silhouette(K, R, C)
        self.assertTrue(np.all(sil["world"][sil["visible"], 2] >= -1e-6), "nothing below the ground is visible")
        self.assertTrue((~sil["visible"] & (sil["world"][:, 2] < 0)).any(), "the buried ends are kept, hidden")
        c = sil["contact"]
        self.assertTrue(c.any())
        self.assertLess(float(np.abs(sil["world"][c, 2]).max()), 1e-9)
        near = c & sil["visible"]
        far = c & ~sil["visible"]
        self.assertTrue(near.any() and far.any(), "the contact's near side is seen, its far side is behind the body")
        self.assertLess(float(sil["world"][near, 1].mean()), float(sil["world"][far, 1].mean()))
        # a contact normal lies across the contact curve in the picture (not along it)
        idx = np.nonzero(sil["branch"] == 4)[0]
        idx = idx[np.argsort(sil["s"][idx])]
        tg = np.gradient(sil["px"][idx], axis=0)
        tg /= np.linalg.norm(tg, axis=1, keepdims=True)
        self.assertLess(float(np.abs(np.einsum("ij,ij->i", tg, sil["normal"][idx])).max()), 0.05)

    def test_its_mesh_is_closed_and_faces_out(self):
        V, F = arch().mesh(step=1.0, ring=24)
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        volume = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)
        self.assertGreater(volume, 0, "outward faces give a positive volume")
        edges = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        self.assertTrue(np.all(counts == 2), "every edge is shared by two faces: closed")


class Snap(unittest.TestCase):
    def test_a_rough_trace_snaps_onto_the_bodys_edge(self):
        img = np.zeros((400, 400, 3), np.uint8)
        img[:] = np.linspace(150, 210, 400, dtype=np.uint8)[:, None, None]            # a sky gradient
        cv2.circle(img, (200, 220), 100, (70, 75, 80), -1, cv2.LINE_AA)
        a = np.linspace(-2.6, -0.5, 14)
        rng = np.random.default_rng(1)
        rough = np.c_[200 + (100 + rng.normal(0, 3, 14) + 4) * np.cos(a), 220 + (100 + rng.normal(0, 3, 14) + 4) * np.sin(a)]
        tr = {"photo": "p", "parts": [{"owner": "o", "stretches": [{"kind": "sky", "points": rough.tolist()}]}]}
        res = trace.snap(img, tr, cal={"kinds": {"sky": {"sigmaPx": 1.0, "inGraph": True}}})
        found = np.asarray([r["found"] for r in res["points"]])
        dist = np.abs(np.linalg.norm(found - [200, 220], axis=1) - 100)
        self.assertLess(float(np.median(dist)), 0.8, "the found edge is the circle's")
        self.assertTrue(all(r["inGraph"] for r in res["points"]))

    def test_an_ideal_step_is_found_where_it_is_whichever_way_the_trace_runs(self):
        # snap-1 found it 1.5 px off, always to the same side of the trace's normal: the clipped colour map is a
        # plateau some 4 px wide on a strong edge, and the texture-only region term tipped the path to its end
        from tools.survey import edges
        for lo, hi in ((40, 200), (120, 140)):
            img = np.full((300, 400, 3), lo, np.uint8)
            img[:, 200:] = hi                      # pixel 199 dark, 200 bright: the edge at x = 200 (corner convention)
            maps, feats = edges.edge_maps(img), edges.feature_stack(img)
            for pts in ([[195, 50], [195, 250]], [[195, 250], [195, 50]], [[204, 50], [204, 250]], [[204, 250], [204, 50]]):
                res = trace.snap_points(maps, feats, img, np.array(pts, float))
                x = float(np.median(res["found"][:, 0]))
                self.assertAlmostEqual(x, 200.0, delta=0.2, msg=f"contrast {lo}-{hi}, trace {pts}: found {x}")
        # an edge between pixel centres (anti-aliased at 199.8), and one slanted across the rows
        cov = np.clip(np.arange(400) + 1.0 - 199.8, 0, 1)   # pixel k covers [k, k + 1]: corner convention
        img = np.repeat(np.repeat((40 + 160 * cov)[None, :, None], 300, 0), 3, 2).round().astype(np.uint8)
        res = trace.snap_points(edges.edge_maps(img), edges.feature_stack(img), img, np.array([[195, 50], [195, 250]], float))
        self.assertAlmostEqual(float(np.median(res["found"][:, 0])), 199.8, delta=0.2)
        yy, xx = np.mgrid[0:300, 0:400].astype(np.float32) + 0.5   # pixel centres, corner convention
        d = (xx - (150 + 0.3 * yy)) / math.hypot(1, 0.3)
        img = np.repeat((40 + 160 * np.clip(d + 0.5, 0, 1))[..., None], 3, 2).round().astype(np.uint8)
        res = trace.snap_points(edges.edge_maps(img), edges.feature_stack(img), img,
                                np.array([[161.0, 50], [221.0, 250]]))
        f = res["found"]
        self.assertLess(abs(float(np.median((f[:, 0] - (150 + 0.3 * f[:, 1])) / math.hypot(1, 0.3)))), 0.2)

    def test_what_the_looker_says_of_an_edge_widens_its_sigma_and_is_marked_a_heuristic(self):
        img = np.zeros((400, 400, 3), np.uint8)
        img[:] = np.linspace(150, 210, 400, dtype=np.uint8)[:, None, None]
        cv2.circle(img, (200, 220), 100, (70, 75, 80), -1, cv2.LINE_AA)
        a = np.linspace(-2.6, -0.5, 14)
        pts = np.c_[200 + 103 * np.cos(a), 220 + 103 * np.sin(a)].tolist()
        cal = {"kinds": {"sky": {"sigmaPx": 1.0, "inGraph": True}}}

        def rows(**said):
            return trace.snap(img, {"photo": "p", "parts": [{"owner": "o", "stretches": [{"kind": "sky", "points": pts, **said}]}]}, cal=cal)["points"]
        plain, clear = rows(), rows(definition="clear", form="angled")
        self.assertTrue(all(r["sigmaPx"] == 1.0 and "heuristic" not in r for r in plain + clear))
        hard = rows(definition="camouflaged", form="smooth")
        want = trace.HEURISTIC_SIGMA["definition"]["camouflaged"] * trace.HEURISTIC_SIGMA["form"]["smooth"]
        self.assertTrue(all(r["sigmaPx"] == want and r["heuristic"] and "camouflaged" in r["sigmaBasis"] for r in hard))
        self.assertGreater(want, trace.HEURISTIC_SIGMA["definition"]["soft"])
        self.assertEqual([r["found"] for r in hard], [r["found"] for r in plain], "the label changes the sigma, never the edge")
        with self.assertRaises(ValueError):
            rows(definition="fuzzy")

    def test_an_unknown_kind_or_an_ownerless_part_is_refused(self):
        img = np.zeros((50, 50, 3), np.uint8)
        with self.assertRaises(ValueError):
            trace.snap(img, {"photo": "p", "parts": [{"owner": "o", "stretches": [{"kind": "edge", "points": [[1, 1], [9, 9]]}]}]}, cal={})
        with self.assertRaises(ValueError):
            trace.snap(img, {"photo": "p", "parts": [{"owner": "", "stretches": [{"kind": "sky", "points": [[1, 1], [9, 9]]}]}]}, cal={})

    def test_a_persons_line_measures_where_the_snap_cannot_and_only_confirms_where_it_can(self):
        img = np.full((300, 300, 3), 180, np.uint8)
        cv2.rectangle(img, (0, 150), (299, 299), (90, 90, 90), -1)
        line = [[20.0, 150.0], [280.0, 150.0]]
        tr = {"photo": "p", "parts": [{"owner": "a", "stretches": [{"kind": "shadow", "source": "person", "points": line}]},
                        {"owner": "b", "stretches": [{"kind": "sky", "source": "person", "points": line}]}]}
        res = trace.snap(img, tr, cal={"kinds": {"sky": {"sigmaPx": 1.0, "inGraph": True}, "shadow": {"inGraph": False}}})
        a = [r for r in res["points"] if r["owner"] == "a"]
        b = [r for r in res["points"] if r["owner"] == "b"]
        self.assertTrue(all(r["measuredBy"] == "person" and r["inGraph"] and r["found"] == r["person"] for r in a))
        self.assertTrue(all(r["measuredBy"] == "snap" and r["source"] == "person" for r in b))


class PersonLines(unittest.TestCase):
    def test_a_drawn_stroke_reads_back_as_one_ordered_line_through_its_middle(self):
        photo = np.full((400, 600, 3), 128, np.uint8)
        drawing = photo.copy()
        a = np.linspace(0.3, 2.8, 200)
        arc = np.c_[300 + 150 * np.cos(a), 300 - 150 * np.sin(a)]
        cv2.polylines(drawing, [np.round(arc).astype(np.int32)], False, (0, 255, 0), 4)
        lines = person.lines(photo, drawing)
        self.assertEqual(len(lines), 1)
        l = lines[0]
        r = np.linalg.norm(l - [300, 300], axis=1)
        self.assertLess(float(np.abs(r - 150).max()), 1.6, "on the stroke's middle")
        ang = np.unwrap(np.arctan2(300 - l[:, 1], l[:, 0] - 300))
        d = np.diff(ang)
        self.assertTrue(np.all(d > 0) or np.all(d < 0), "in order along the stroke")

    def test_a_drawing_that_is_not_the_photo_is_refused(self):
        with self.assertRaises(ValueError):
            person.lines(np.zeros((10, 10, 3), np.uint8), np.zeros((10, 12, 3), np.uint8))


def _snapped_from_truth(t, cams, kind="sky", sigma=1.0, noise=0.0, seed=0):
    """What the snap would give for a perfectly traced tube: its visible rim, owner 'all', plus its body mask."""
    rng = np.random.default_rng(seed)
    out = []
    for pid, (K, R, C) in cams.items():
        sil = t.silhouette(K, R, C, image_size=(1280, 960))
        m = sil["visible"] & ~sil["contact"]
        px = sil["px"][m][::2] + rng.normal(0, noise, (int(m[::1].sum() + 1) // 2 + 1, 2))[: len(sil["px"][m][::2])]
        V, F = t.mesh(step=1.0, ring=24)
        uv, z = project(K, R, C, V)
        mask = np.zeros((960, 1280), np.uint8)
        for f in F:
            if (z[f] > 0).all() and (V[f, 2] > -0.5).any():
                cv2.fillConvexPoly(mask, np.round(uv[f]).astype(np.int32), 1)
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out.append({"photo": pid, "size": [1280, 960],
                    "points": [{"owner": "all", "kind": kind, "found": p.tolist(), "inGraph": True, "sigmaPx": sigma}
                               for p in px],
                    "parts": [{"owner": "all", "closed": True, "outline": c[:, 0, :].astype(float).tolist()} for c in cs if len(c) > 8],
                    "calibration": {kind: {"sigmaPx": sigma, "biasPx": 0.0, "inGraph": True}}})
    return out


def _ring_of_cameras(n=6, dist=110.0):
    cams = {}
    for i in range(n):
        a = 2 * np.pi * i / n + 0.3
        h = 1.6 if i % 2 else 45.0
        cams[f"c{i}"] = look([dist * np.cos(a), dist * np.sin(a), h], [0, 0, 3])
    return cams


class HullAndWriggle(unittest.TestCase):
    def test_the_hull_of_the_traced_outlines_seeds_a_tube_near_the_body(self):
        t = arch()
        cams = _ring_of_cameras(10)              # a hull of few views is loose: 6 give 1.2 m, 10 give 0.7 m
        sn = _snapped_from_truth(t, cams)
        hl = hull.carve({k: v for k, v in cams.items()}, sn, (np.array([-60, -30, 0.0]), np.array([60, 30, 20.0])), voxel=0.75)
        seed, spans = hull.seed_tube(hl, ["all"], control_every_m=8)
        V, _ = seed.mesh()
        V = V[V[:, 2] > 0.2]
        self.assertLess(float(np.median(np.abs(t.surface_distance(V)))), 0.8, "the seed's skin is near the body's")
        self.assertEqual(list(spans), ["all"])

    def test_a_contact_seen_at_a_grazing_angle_does_not_bound_the_body(self):
        """A drone 45 m up sees the ground contact 20 m off steeply; a camera at eye height sees it 60 m off along
        the ground, where 0.2 deg of camera moves it tens of metres. Only the drone's contacts bound the box. Can
        fail: with no limit (``max_err_m`` infinite) the grazing ones are kept."""
        def contacts_of(cam, ground):
            K, R, C = cam
            q = (ground - C) @ R.T
            return [{"kind": "contact", "found": (q[i, :2] / q[i, 2] * K[0, 0] + K[:2, 2]).tolist()} for i in range(len(q))]
        y = np.linspace(-5, 5, 12)
        steep, grazing = np.c_[np.full(12, 20.0), y, np.zeros(12)], np.c_[np.full(12, -60.0), y, np.zeros(12)]
        cams = {"drone": look([0, 0, 45.0], [20, 0, 0]), "eye": look([0, 0, 1.6], [-60, 0, 0])}
        sn = [{"photo": "drone", "points": contacts_of(cams["drone"], steep)},
              {"photo": "eye", "points": contacts_of(cams["eye"], grazing)}]
        kept = hull.contacts(cams, sn)
        self.assertEqual(len(kept), 12)
        np.testing.assert_allclose(kept[:, 0], 20.0, atol=1e-6)
        self.assertEqual(len(hull.contacts(cams, sn, max_err_m=np.inf)), 24)
        only_eye = hull.contacts(cams, sn[1:])               # too few sure ones: the surest tenth, at least ten
        self.assertEqual(len(only_eye), hull.CONTACT_MIN)

    def test_the_wriggle_recovers_the_tube_from_its_traced_outline_and_says_why_it_stopped(self):
        t = arch()
        cams = _ring_of_cameras()
        sn = _snapped_from_truth(t, cams, noise=0.5)
        start = Tube(t.control + np.c_[np.zeros(len(t.control)), np.full(len(t.control), 1.2), np.full(len(t.control), -0.8)],
                     t.radii * 1.25, t.caps)
        prob = wriggle.Problem(wriggle.photos_from(cams, sn), {"all": [0.0, 1e9]}, refine_cameras=False, step=1.0)
        before = np.median(np.abs(t.surface_distance(start.mesh()[0])))
        res = wriggle.wriggle(prob, start, max_rounds=1, max_iterations=15, log=lambda *_: None)
        fit = res["solution"]["tube"]
        after = np.median(np.abs(t.surface_distance(fit.mesh()[0])))
        self.assertGreater(before, 0.8)
        self.assertLess(after, 0.15, f"the fit lies on the body (median {after:.3f} m)")
        self.assertTrue(res["stopped"])
        self.assertTrue(res["rounds"][0]["kept"])

    def test_a_parts_span_stretches_with_the_tube(self):
        """Spans are measured on the seed; when the fit lengthens the body, each part keeps its share of the length.
        Fixed in the seed's metres, the far part's points fall past its span and match nothing (L5 seed 4: the
        truth, 214 m against the seed's 185, matched 49% of its points). Can fail: without ``span_length`` they
        stay unmatched."""
        t = arch()
        L = t.length()
        K, R, C = look([0, -110, 20.0], [0, 0, 3])
        sil = t.silhouette(K, R, C, image_size=(1280, 960))
        m = sil["visible"] & ~sil["contact"] & (sil["s"] > 0.05 * L) & (sil["s"] < 0.95 * L)
        found, s = sil["px"][m], sil["s"][m]
        owner = np.where(s < 0.5 * L, "a", "b").astype(object)
        n = len(found)
        photo = wriggle.Photo("c", K, R, C, (1280, 960), found, np.full(n, "sky", dtype=object), owner,
                              np.ones(n), np.zeros(n))
        L0 = 0.7 * L                                       # the seed was 30% shorter
        spans = {"a": [0.0, 0.5 * L0], "b": [0.5 * L0, L0]}
        _, fixed = wriggle.residuals(t, photo, spans)
        r, stretched = wriggle.residuals(t, photo, spans, span_length=L0)
        far = s > L0 + 2.0
        self.assertGreater(int(far.sum()), 10)
        self.assertLess(fixed[far].mean(), 0.2, "past the seed's length the far part matches nothing")
        self.assertGreater(stretched.mean(), 0.95, "stretched, every part's points find their own part")
        self.assertLess(float(np.median(np.abs(r[stretched]))), 0.5)
        prob = wriggle.Problem([photo], spans)
        wriggle.solve(prob, t, max_iterations=1)
        self.assertAlmostEqual(prob.span_length, L, msg="unset, the spans are the first solved tube's")


class SuspectCamera(unittest.TestCase):
    def test_a_photo_whose_camera_is_off_is_flagged_and_the_others_are_not(self):
        from tools.factorgraph import lm
        t = arch()
        cams = _ring_of_cameras()
        sn = _snapped_from_truth(t, cams, noise=0.5)
        K, R, C = cams["c2"]
        Rwc, C2 = lm.retract("pose", (R.T, C), np.r_[0.0, np.radians(1.0), 0.0, 0.0, 0.0, 0.0])
        off = dict(cams, c2=(K, Rwc.T, C2))           # the photo's camera as a bad camera step gave it
        prob = wriggle.Problem(wriggle.photos_from(off, sn), {"all": [0.0, 1e9]})
        self.assertFalse(prob.refine_cameras, "the cameras are held by default")
        per = []
        for p in prob.photos:
            r, hit = wriggle.residuals(t, p, prob.spans)
            per.append({"photo": p.id, "residualPx": r, "matched": hit})
        flags = {k: v["suspectCamera"] for k, v in wriggle.part_costs(prob, {"perPhoto": per})["photos"].items()}
        self.assertEqual([k for k, v in flags.items() if v], ["c2"])


class PhotoGate(unittest.TestCase):
    def test_only_the_outline_near_the_model_is_the_models_to_explain(self):
        m = np.zeros((300, 400), np.uint8)
        cv2.circle(m, (200, 150), 60, 1, -1)
        model = m.astype(bool)
        src = model.copy()
        src[250:, :] = True                        # a wide ground the model does not explain, its edge far away
        self.assertGreater(outline_agreement(src, model, 2.0), 0.9)
        self.assertLess(outline_agreement(src, model, 2.0, near_px=None), 0.6, "the whole picture's measure")
        shifted = np.roll(model, 8, axis=1)
        self.assertLess(outline_agreement(src, shifted, 2.0), 0.4, "a pose 8 px off still fails")


if __name__ == "__main__":
    unittest.main()


def test_snap_2_takes_the_first_edge_from_outside_not_the_strongest(tmp_path):
    """snap-2 (the outward scan, a candidate): a pale sky over a mid-grey body with a black stripe 6 px inside it.
    Scanned from the sky, it stops at the sky edge to a fraction of a pixel; scanned from the other side it meets the
    stripe first: the scan keeps the first edge it meets, which is both its strength and its tail of wrong edges."""
    import cv2
    import numpy as np

    from tools.survey import trace

    img = np.full((200, 300, 3), 230, np.uint8)
    img[100:, :] = 120                       # the body from row 100 down
    img[106:110, :] = 10                     # a strong stripe inside it
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    path = tmp_path / "edge.png"
    cv2.imwrite(str(path), img)
    pts = np.array([[40.0, 103.0], [260.0, 103.0]])          # a trace 3 px inside the body
    N = trace._normals(trace._resample(pts, trace.STEP_PX, False), False)
    up = -1.0 if N[0, 1] > 0 else 1.0                          # the normal's sign that points at the sky
    sky = trace.scan_points(str(path), pts, up)
    edge_row = 100.0                                           # corner convention: the boundary between rows 99, 100
    assert np.nanmedian(np.abs(sky["found"][:, 1] - edge_row)) < 0.3, np.nanmedian(sky["found"][:, 1])
    below = trace.scan_points(str(path), pts, -up)
    assert np.nanmedian(below["found"][:, 1]) > 105.0
