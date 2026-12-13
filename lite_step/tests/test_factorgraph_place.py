"""Each photo's own sun and its own place on the earth (tools/factorgraph/place.py)."""
import unittest

import numpy as np

try:
    import scipy  # noqa: F401
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

if HAVE:
    from tools.factorgraph import graph as G
    from tools.factorgraph import place, sun

ORIGIN = (40.748441, -73.985664)    # a city block
HEADING = 28.9                      # its street grid's +Y, degrees from north


def _look_at(c, target):
    """R_project_cam (OpenCV axes: x right, y down, z forward) for a camera at ``c`` looking at ``target``."""
    z = np.asarray(target, float) - np.asarray(c, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


K = [[1500.0, 0.0, 960.0], [0.0, 1500.0, 640.0], [0.0, 0.0, 1.0]]


@unittest.skipUnless(HAVE, "needs scipy")
class Earth(unittest.TestCase):
    def test_a_place_goes_into_the_project_frame_and_back(self):
        for lat, lon, h in [(40.7593, -73.9794, 260.0), (40.7300, -74.0100, 2.0), ORIGIN + (0.0,)]:
            p = place.to_project(lat, lon, h, ORIGIN, HEADING)
            la, lo, hh = place.from_project(p, ORIGIN, HEADING)
            self.assertAlmostEqual(la, lat, places=9)
            self.assertAlmostEqual(lo, lon, places=9)
            self.assertAlmostEqual(hh, h, places=4)

    def test_a_camera_across_the_antimeridian_keeps_a_sigma_in_metres(self):
        g = G.Graph()
        g.add_node(G.Node("cam", "camera_pose", [], {"R": np.eye(3).tolist(), "c": [5.0, 0.0, 10.0]}))
        g.add_node(G.Node("heading", "heading", [], {"v": [0.0]}))
        g.add_node(G.Node("geo", "geo", [], {"v": [0.0, 179.99999]}))
        g.add_factor(G.Factor("hp", "heading_prior", ["heading"], 0.0, 1.0, "t"))
        g.add_factor(G.Factor("gp", "geo_prior", ["geo"], [0.0, 179.99999], 1e-5, "t"))
        g.add_factor(G.Factor("pose", "gauge_prior", ["cam"], {"R": np.eye(3).tolist(), "c": [5.0, 0.0, 10.0]},
                              [1e-3] * 3 + [2.0] * 3, "t"))
        pg = place.photo_geo(G.solve(g), "cam")
        self.assertLess(max(pg["sigmaM"]), 10.0)

    def test_north_is_at_the_heading_and_the_earth_curves_away(self):
        # 2 km due north of the origin, on the ground: along compass 0, which is HEADING to the left of +Y
        p = place.to_project(ORIGIN[0] + 2000.0 / 111_034.0, ORIGIN[1], 0.0, ORIGIN, HEADING)
        bearing = (HEADING + np.degrees(np.arctan2(p[0], p[1]))) % 360.0
        self.assertLess(min(bearing, 360.0 - bearing), 0.01)
        self.assertAlmostEqual(float(np.hypot(p[0], p[1])), 2000.0, delta=3.0)
        self.assertAlmostEqual(p[2], -2000.0 ** 2 / (2 * 6_371_000.0), delta=0.05)   # the drop, ~0.31 m


@unittest.skipUnless(HAVE, "needs scipy")
class PhotoGeo(unittest.TestCase):
    def _graph(self, pins, pin_sigma=5.0, heading_sigma=10.0):
        """Three cameras on a 60 m box; each camera's place stated on the earth by ``pins`` (camera id -> lat, lon,
        h), the box seen in every photo and two of its corners from the model. Only the pins say where north is."""
        corners = {f"p{i}": np.array([x, y, z]) for i, (x, y, z) in enumerate(
            [(a, b, c) for a in (-30, 30) for b in (-20, 20) for c in (0, 60)])}
        cams = {"c0": np.array([400.0, -900.0, 120.0]), "c1": np.array([-700.0, 300.0, 40.0]),
                "c2": np.array([200.0, 800.0, 300.0])}
        g = G.Graph()
        rng = np.random.default_rng(7)
        for ck, c in cams.items():
            R = _look_at(c, [0, 0, 30])
            g.add_node(G.Node(ck, "camera_pose", [], {"R": (R @ place_rot(0.01)).tolist(), "c": (c + 15).tolist()}))
            for pk, p in corners.items():
                uv, _ = G.project(K, R, c, p)
                if pk not in g.nodes:
                    g.add_node(G.Node(pk, "tie_point", [], {"p": (p + 3.0).tolist()}))
                g.add_factor(G.Factor(f"r/{ck}/{pk}", "reprojection", [ck, pk], (uv + rng.normal(0, 0.5, 2)).tolist(),
                                      0.7, ck, K=K))
        for pk in ("p0", "p7"):      # the model: the box's corners in the project frame (its axes on the grid)
            g.add_factor(G.Factor(f"m/{pk}", "control_prior", [pk], corners[pk].tolist(), 0.5, "the model"))
        g.add_node(G.Node("heading", "heading", [], {"v": [HEADING + 4.0]}))
        g.add_node(G.Node("geo", "geo", [], {"v": list(ORIGIN)}))
        g.add_factor(G.Factor("hp", "heading_prior", ["heading"], HEADING + 4.0, heading_sigma, "street grid"))
        g.add_factor(G.Factor("gp", "geo_prior", ["geo"], list(ORIGIN), 1e-6, "the object's address"))
        for ck, pin in pins.items():
            g.add_factor(G.Factor(f"pin/{ck}", "camera_geo", [ck, "heading", "geo"],
                                  {"lat": pin[0], "lon": pin[1], "h": pin[2]}, pin_sigma, f"{ck} map pin",
                                  kernel="huber"))
        return g, cams

    def test_the_pins_fix_north_and_each_photo_gets_its_place_with_a_sigma(self):
        truth = {ck: place.from_project(c, ORIGIN, HEADING) for ck, c in self._graph({})[1].items()}
        g, cams = self._graph(truth)
        sol = G.solve(g)
        self.assertTrue(sol.converged, sol.message)
        h = float(sol.estimates["heading"]["v"][0])
        h_sig = float(np.sqrt(sol.covariance["heading"][0][0]))
        self.assertLess(abs(h - HEADING), 3 * h_sig + 0.05, "the pins bring north back from the 4 degree prior")
        self.assertLess(h_sig, 1.0)
        for ck in cams:
            pg = place.photo_geo(sol, ck)
            lat, lon, _ = truth[ck]
            e = np.radians(pg["lon"] - lon) * 6378137.0 * np.cos(np.radians(lat))
            n = np.radians(pg["lat"] - lat) * 6378137.0
            self.assertLess(np.hypot(e, n), 3 * max(pg["sigmaM"][:2]) + 0.5, ck)
            self.assertLess(max(pg["sigmaM"]), 5.0, "no less sure than its own 5 m pin")

    def test_a_pin_on_the_object_instead_of_the_camera_is_outside_its_gate(self):
        truth = {ck: place.from_project(c, ORIGIN, HEADING) for ck, c in self._graph({})[1].items()}
        wrong = dict(truth, c1=place.from_project([0.0, 0.0, 0.0], ORIGIN, HEADING))   # the page's object pin
        g, _ = self._graph(wrong)
        sol = G.solve(g)
        bad = {r["id"] for r in sol.residuals if r.get("enabled") and not r["inlier"]}
        self.assertEqual(bad, {"pin/c1"})


def place_rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@unittest.skipUnless(HAVE, "needs scipy")
class PhotoSun(unittest.TestCase):
    def _graph(self, stated, true_when, clock_sigma=4000.0):
        """One photo: three posts and their shadow tips in the project frame, cast by the sun at ``true_when``; the
        camera says ``stated``. Its sun is measured by the shadows and predicted by the almanac."""
        az, el = sun.position(*ORIGIN, true_when)
        s = sun.toward_sun(az, el, HEADING)
        g = G.Graph()
        g.add_node(G.Node("heading", "heading", [], {"v": [HEADING]}))
        g.add_node(G.Node("geo", "geo", [], {"v": list(ORIGIN)}))
        g.add_node(G.Node("sun/p1", "sun", [], {"v": [180.0, 30.0]}))
        g.add_node(G.Node("clock/p1", "clock", [], {"v": [0.0]}))
        g.add_factor(G.Factor("hp", "heading_prior", ["heading"], HEADING, 0.05, "street grid"))
        g.add_factor(G.Factor("gp", "geo_prior", ["geo"], list(ORIGIN), 1e-4, "address"))
        g.add_factor(G.Factor("cp", "clock_prior", ["clock/p1"], 0.0, clock_sigma, "camera clock, zone unsure"))
        for i, base in enumerate([(0.0, 0.0), (10.0, 4.0), (-6.0, 9.0)]):
            top = np.array([base[0], base[1], 5.0])
            tip = top - s * (5.0 / s[2])
            g.add_node(G.Node(f"top{i}", "tie_point", [], {"p": top.tolist()}))
            g.add_node(G.Node(f"tip{i}", "tie_point", [], {"p": tip.tolist()}))
            g.add_factor(G.Factor(f"t{i}", "control_prior", [f"top{i}"], top.tolist(), 0.01, "test"))
            g.add_factor(G.Factor(f"s{i}", "control_prior", [f"tip{i}"], tip.tolist(), 0.01, "test"))
            g.add_factor(G.Factor(f"sd{i}", "sun_direction", ["heading", "sun/p1", f"top{i}", f"tip{i}"], {},
                                  0.005, "shadow in p1"))
        g.add_factor(G.Factor("eph", "sun_ephemeris", ["sun/p1", "geo", "clock/p1"], {"when": stated}, 0.05,
                              "almanac"))
        return g, (az, el)

    def test_the_shadows_measure_the_photos_sun(self):
        g, (az, el) = self._graph("2017-08-16T19:01:29-04:00", "2017-08-16T19:01:29-04:00")
        sol = G.solve(g)
        ps = place.photo_sun(sol, "sun/p1")
        self.assertAlmostEqual(ps["azimuth"], az, delta=0.2)
        self.assertAlmostEqual(ps["elevation"], el, delta=0.2)
        self.assertLess(max(ps["sigmaDeg"]), 0.5)
        self.assertLess(abs(float(sol.estimates["clock/p1"]["v"][0])), 120.0)

    def test_a_camera_clock_an_hour_off_shows_in_its_own_clock_node(self):
        # the camera was left on standard time in August: it says 18:01 for a sun that stood at 19:01 EDT
        g, _ = self._graph("2017-08-16T18:01:29-04:00", "2017-08-16T19:01:29-04:00")
        sol = G.solve(g)
        clk = float(sol.estimates["clock/p1"]["v"][0])
        self.assertAlmostEqual(clk, 3600.0, delta=120.0)
        self.assertTrue(all(r["inlier"] for r in sol.residuals if r.get("enabled")))

    def test_the_almanac_row_is_zero_at_the_stated_time_and_not_an_hour_later(self):
        when = "2023-10-01T11:00:51-04:00"
        az, el = sun.position(*ORIGIN, when)
        np.testing.assert_allclose(place.sun_ephemeris_residual([az, el], ORIGIN, 0.0, when), 0.0, atol=1e-9)
        self.assertGreater(np.linalg.norm(place.sun_ephemeris_residual([az, el], ORIGIN, 3600.0, when)), 5.0)


if __name__ == "__main__":
    unittest.main()
