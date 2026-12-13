"""Pixel evidence by source (spec "Pixel evidence by source and fixed measuring tools", A2 to A4): the trace record
(contract survey-trace 2.0, its fixtures copied from infrastructure ``contracts/survey-trace/fixtures``), which
source becomes the measurement (the A3 table, one test per row, on a picture where the snap agrees, fails or cannot
measure), and the source calibration's rules."""
import copy
import json
import unittest
from pathlib import Path

import numpy as np

from tools.survey import sources as S
from tools.survey import trace

FIX = Path(__file__).parent / "fixtures" / "survey_trace"


class Contract(unittest.TestCase):
    def test_a_2_0_trace_with_every_source_and_field_reads_and_round_trips(self):
        raw = json.loads((FIX / "trace_2_0.json").read_text(encoding="utf-8"))
        tr = trace.read(raw)
        self.assertEqual(trace.read(tr), tr, "what read gives, read gives back unchanged")
        self.assertEqual(json.loads(json.dumps(tr)), tr)
        st = {s["id"]: s for p in tr["parts"] for s in p["stretches"]}
        self.assertEqual((st["s1"]["source"], st["s1"]["drawing"]), ("person", "drawings/photo-06-outline.png"))
        self.assertEqual((st["s2"]["source"], st["s2"]["by"]), ("agent", "model-id"))
        self.assertEqual((st["s3"]["measure"], st["s3"]["source"]), ("line", "agent"))
        self.assertEqual(st["s7"]["source"], "agent", "no source: the agent's")
        corner = next(f for f in tr["features"] if f["kind"] == "corner")
        self.assertEqual(corner["edges"], ["s7", "s8"])
        self.assertEqual([u["why"] for u in tr["unused"]], ["far from every part", "awaiting look"])
        self.assertEqual(raw, json.loads((FIX / "trace_2_0.json").read_text(encoding="utf-8")), "input untouched")
        # every field of the file survives the read
        for i, p in enumerate(raw["parts"]):
            for j, s in enumerate(p["stretches"]):
                for k, v in s.items():
                    self.assertEqual(tr["parts"][i]["stretches"][j][k], v, k)

    def test_a_1_0_trace_reads_with_the_agent_as_source_and_ids_by_place(self):
        tr = trace.read(json.loads((FIX / "trace_1_0.json").read_text(encoding="utf-8")))
        self.assertEqual(tr["version"], "2.0")
        st = tr["parts"][0]["stretches"]
        self.assertEqual([s["id"] for s in st], ["p0s0", "p0s1", "p0s2"])
        self.assertEqual([s["source"] for s in st], ["agent", "agent", "person"])

    def test_a_2_1_trace_carries_the_cast_shadows_edge_and_2_0_refuses_it(self):
        raw = json.loads((FIX / "trace_2_1.json").read_text(encoding="utf-8"))
        tr = trace.read(raw)
        self.assertEqual(tr["version"], "2.1")
        self.assertIn("cast", [s["kind"] for p in tr["parts"] for s in p["stretches"]])
        self.assertEqual(trace.read(tr), tr)
        old = copy.deepcopy(raw)
        old["version"] = "2.0"
        with self.assertRaisesRegex(ValueError, "2.1"):
            trace.read(old)
        self.assertEqual(trace.read(json.loads((FIX / "trace_2_0.json").read_text(encoding="utf-8")))["version"], "2.0")

    def test_every_invalid_fixture_is_refused(self):
        names = json.loads((FIX / "invalid" / "index.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(names), 9)
        for name in names:
            with self.subTest(name), self.assertRaises(ValueError):
                trace.read(json.loads((FIX / "invalid" / name).read_text(encoding="utf-8")))

    def test_a_stretch_id_used_twice_or_a_corner_on_a_stretch_not_in_the_file_is_refused(self):
        raw = json.loads((FIX / "trace_2_0.json").read_text(encoding="utf-8"))
        twice = copy.deepcopy(raw)
        twice["parts"][1]["stretches"][0]["id"] = "s1"
        with self.assertRaisesRegex(ValueError, "twice"):
            trace.read(twice)
        default_twice = copy.deepcopy(raw)       # a given id that is another stretch's default name
        default_twice["parts"][0]["stretches"][0]["id"] = "p1s0"
        del default_twice["parts"][1]["stretches"][0]["id"]
        with self.assertRaisesRegex(ValueError, "twice"):
            trace.read(default_twice)
        lost = copy.deepcopy(raw)
        lost["features"][2]["edges"] = ["s7", "s99"]
        with self.assertRaisesRegex(ValueError, "s99"):
            trace.read(lost)
        trace.read(raw)

    def test_a_version_other_than_2_0_is_refused(self):
        raw = json.loads((FIX / "trace_2_0.json").read_text(encoding="utf-8"))
        raw["version"] = "3.0"
        with self.assertRaises(ValueError):
            trace.read(raw)


def _picture():
    """Bright above y = 150, dark below: one clear edge across the picture."""
    img = np.full((300, 300, 3), 200, np.uint8)
    img[150:] = 60
    return img


SNAP_CAL = {"kinds": {"sky": {"sigmaPx": 1.0, "biasPx": 0.0, "inGraph": True}, "shadow": {"inGraph": False}}}


def _sources(person=(0.5, 0.5), agent=(1.0, 1.0)):
    """A source calibration with the given (line, point) sigmas for the person and the agent."""
    def kinds(line, point):
        return {k: {"biasPx": 0.0, "sigmaLinePx": line, "sigmaPointPx": point, "correlationPx": 40}
                for k in S.MEASURED_KINDS}
    return S.check({"sources": {"person": {"status": "provisional", "kinds": kinds(*person)},
                                "agent": {"status": "set", "kinds": kinds(*agent)},
                                "snap": {"status": "provisional", "method": trace.SNAP_METHOD, "correlationPx": 20,
                                         "sigmaLinePx": None}}}, snap_cal=SNAP_CAL)


def _snap(*stretches):
    """Each stretch (kind, source, y of the line, extra fields) on the picture's one edge, as its own part."""
    parts = [{"owner": f"o{i}", "stretches": [{"id": f"s{i}", "kind": kind, "source": src,
                                               "points": [[30.0, y], [270.0, y]], **extra}]}
             for i, (kind, src, y, extra) in enumerate(stretches)]
    tr = {"version": "2.0", "photo": "p", "parts": parts}
    return trace.snap(_picture(), tr, cal=SNAP_CAL, sources=_sources()), tr


class WhichSourceMeasures(unittest.TestCase):
    """One test per row of the A3 table. The edge is at y = 150; a line 1 px off agrees with the snap, one 8 px off
    does not (three combined sigmas: 4.0 px for the person, 5.2 px for the agent here)."""

    def rows(self, res, sid):
        return [r for r in res["points"] if r["stretchId"] == sid]

    def test_the_snap_agrees_on_a_calibrated_kind_so_the_snapped_edge_enters_with_the_snaps_sigma(self):
        res, _ = _snap(("sky", "person", 151.0, {}), ("sky", "agent", 149.0, {}))
        for sid in ("s0", "s1"):
            rows = self.rows(res, sid)
            self.assertTrue(rows and all(r["measuredBy"] == "snap" and r["inGraph"] and r["sigmaPx"] == 1.0
                                         for r in rows))
            self.assertLess(float(np.median([abs(r["found"][1] - 149.5) for r in rows])), 1.0, "on the edge")
        st = {s["id"]: s for s in res["stretches"]}
        self.assertEqual(st["s0"]["snap"], "agrees")
        self.assertAlmostEqual(abs(st["s0"]["lineOffsetPx"]), 1.0, delta=0.6, msg="the line's distance from the snap")
        self.assertEqual(res["unused"], [])

    def test_where_the_snap_cannot_measure_the_kind_the_line_enters_with_its_sources_sigma(self):
        res, _ = _snap(("shadow", "person", 151.0, {}), ("shadow", "agent", 151.0, {}))
        cal = _sources()
        for sid, src in (("s0", "person"), ("s1", "agent")):
            rows = self.rows(res, sid)
            self.assertTrue(rows and all(r["measuredBy"] == src and r["inGraph"] and r["found"] == r["trace"]
                                         for r in rows))
            self.assertTrue(all(r["sigmaPx"] == S.point_sigma(src, "shadow", cal) for r in rows))
        self.assertGreater(self.rows(res, "s1")[0]["sigmaPx"], self.rows(res, "s0")[0]["sigmaPx"],
                           "an agent's line counts less than a person's")
        self.assertEqual({s["snap"] for s in res["stretches"]}, {"cannot measure this kind"})

    def test_a_person_and_the_snap_disagree_so_the_persons_line_enters_and_the_stretch_is_drawn_red(self):
        res, tr = _snap(("sky", "person", 158.0, {}))
        rows = self.rows(res, "s0")
        self.assertTrue(all(r["measuredBy"] == "person" and r["inGraph"] and r["found"][1] == 158.0 for r in rows))
        self.assertTrue(any(r["disagrees"] for r in rows))
        self.assertEqual(res["unused"], [{"ref": "s0", "what": "stretch", "why": "disagrees"}])
        img = trace.check_picture(_picture(), res, tr)
        self.assertEqual(tuple(int(v) for v in img[158, 150]), trace.RED, "the disagreeing stretch is red")
        agreed, tr2 = _snap(("sky", "person", 151.0, {}))
        self.assertNotEqual(tuple(int(v) for v in trace.check_picture(_picture(), agreed, tr2)[151, 150]), trace.RED)

    def test_an_agent_and_the_snap_disagree_so_nothing_enters_until_the_agent_has_looked(self):
        res, _ = _snap(("sky", "agent", 158.0, {}))
        self.assertTrue(all(not r["inGraph"] and r["measuredBy"] is None for r in self.rows(res, "s0")))
        self.assertEqual(res["unused"], [{"ref": "s0", "what": "stretch", "why": "awaiting look"}])

    def test_an_agent_that_looked_and_keeps_its_line_enters_it_with_the_agents_sigma_and_its_reason(self):
        why = "the snap took the shadow's edge"
        res, _ = _snap(("sky", "agent", 158.0, {"measure": "line", "reason": why}))
        rows = self.rows(res, "s0")
        want = S.point_sigma("agent", "sky", _sources())
        self.assertTrue(all(r["measuredBy"] == "agent" and r["inGraph"] and r["found"][1] == 158.0
                            and r["sigmaPx"] == want for r in rows))
        st = res["stretches"][0]
        self.assertEqual((st["snap"], st["reason"], st["measuredBy"]), ("disagrees", why, "agent"))
        self.assertEqual(res["unused"], [{"ref": "s0", "what": "stretch", "why": "disagrees"}])

    def test_a_line_whose_sigma_is_wider_than_the_snaps_reach_still_disagrees_where_the_snap_runs_out(self):
        """An agent that set a wide sigma (point sigma 7.1 px: three combined sigmas 21 px, past the snap's 12 px
        band): its line 16 px off the edge used to agree with whatever the snap stopped on."""
        wide = _sources(agent=(5.0, 5.0))
        tr = {"version": "2.0", "photo": "p", "parts": [{"owner": "o", "stretches": [
            {"id": "s0", "kind": "sky", "source": "agent", "points": [[30.0, 166.0], [270.0, 166.0]]}]}]}
        res = trace.snap(_picture(), tr, cal=SNAP_CAL, sources=wide)
        rows = self.rows(res, "s0")
        self.assertTrue(any(r["atBand"] for r in rows), "the snap stopped at its band's edge")
        self.assertEqual(res["unused"], [{"ref": "s0", "what": "stretch", "why": "awaiting look"}])
        self.assertTrue(all(not r["inGraph"] for r in rows))
        off = trace.beyond_reach(np.array([1.0, np.nan, -trace.BAND_PX, 3.0]))
        self.assertEqual(off[0], 1.0)
        self.assertTrue(np.isinf(off[1]) and np.isinf(off[2]), "no edge, and the band's edge, are as far as can be")

    def test_kind_unsure_enters_nothing_and_says_so(self):
        res, _ = _snap(("unsure", "agent", 151.0, {}), ("unsure", "person", 151.0, {}))
        self.assertTrue(res["points"] and not any(r["inGraph"] for r in res["points"]), "drawn, never fitted")
        self.assertEqual([u["why"] for u in res["unused"]], ["kind unsure", "kind unsure"])

    def test_one_stretch_gives_one_measurement(self):
        res, _ = _snap(("sky", "person", 151.0, {}), ("sky", "person", 158.0, {}), ("shadow", "agent", 151.0, {}))
        for st in res["stretches"]:
            by = {r["measuredBy"] for r in self.rows(res, st["id"])}
            self.assertEqual(by, {st["measuredBy"]}, "every row of a stretch has the one source that measured it")

    def test_run_writes_the_unused_list_into_the_trace_file_and_nothing_else(self):
        import tempfile
        import cv2
        with tempfile.TemporaryDirectory() as tmp:
            img, tf = Path(tmp) / "p.png", Path(tmp) / "trace.json"
            cv2.imwrite(str(img), _picture())
            raw = {"photo": "p", "parts": [{"owner": "o", "stretches": [
                {"kind": "unsure", "points": [[30.0, 151.0], [270.0, 151.0]]}]}]}
            tf.write_text(json.dumps(raw), encoding="utf-8")
            trace.run(img, tf, Path(tmp) / "out")
            back = json.loads(tf.read_text(encoding="utf-8"))
            self.assertEqual(back.pop("unused"), [{"ref": "p0s0", "what": "stretch", "why": "kind unsure"}])
            self.assertEqual(back, raw)
            self.assertTrue((Path(tmp) / "out" / "trace-check.png").is_file())


def _one_owner(*stretches):
    """Stretches (kind, source, y, x from, x to) of one owner, snapped on the picture's one edge."""
    sts = [{"id": f"s{i}", "kind": kind, "source": src, "points": [[x0, y], [x1, y]]}
           for i, (kind, src, y, x0, x1) in enumerate(stretches)]
    return trace.snap(_picture(), {"version": "2.0", "photo": "p", "parts": [{"owner": "o", "stretches": sts}]},
                      cal=SNAP_CAL, sources=_sources())


class OneStretchOneMeasurement(unittest.TestCase):
    """D7: where a person's and an agent's stretch cover the same outline of one owner, the person's enters and the
    agent's is recorded as agreeing or disagreeing. The edge is at y = 150; the two lines' three combined point
    sigmas here are 4.7 px."""

    def by(self, res):
        return {st["id"]: st for st in res["stretches"]}

    def test_an_agents_line_on_a_persons_enters_nothing_and_agrees(self):
        res = _one_owner(("shadow", "agent", 151.0, 30.0, 270.0), ("shadow", "person", 152.0, 30.0, 270.0))
        st = self.by(res)
        self.assertEqual(st["s0"]["coveredBy"]["stretch"], "s1", "the person's line wins, though listed second")
        self.assertTrue(st["s0"]["coveredBy"]["agrees"] and not st["s0"]["inGraph"])
        self.assertNotIn("coveredBy", st["s1"])
        agent = [r for r in res["points"] if r["stretchId"] == "s0"]
        self.assertTrue(agent and all(not r["inGraph"] and r["coveredBy"] == "s1" for r in agent))
        self.assertTrue(all(r["inGraph"] and r["measuredBy"] == "person" for r in res["points"] if r["stretchId"] == "s1"))
        self.assertEqual(res["unused"], [])

    def test_two_lines_eight_pixels_apart_disagree_and_it_is_on_record(self):
        res = _one_owner(("shadow", "person", 151.0, 30.0, 270.0), ("shadow", "agent", 159.0, 30.0, 270.0))
        cov = self.by(res)["s1"]["coveredBy"]
        self.assertEqual((cov["stretch"], cov["agrees"]), ("s0", False))
        self.assertAlmostEqual(cov["distancePx"], 8.0, delta=0.5)
        self.assertEqual(res["unused"], [{"ref": "s1", "what": "stretch", "why": "disagrees"}])

    def test_where_the_snap_measures_both_the_edge_enters_once(self):
        res = _one_owner(("sky", "person", 151.0, 30.0, 270.0), ("sky", "agent", 149.0, 30.0, 270.0))
        inside = [r for r in res["points"] if r["inGraph"]]
        self.assertTrue(inside and {r["stretchId"] for r in inside} == {"s0"}, "the agent's snapped rows stay out")

    def test_stretches_that_meet_end_to_end_do_not_cover_each_other(self):
        res = _one_owner(("shadow", "person", 151.0, 30.0, 150.0), ("shadow", "agent", 151.0, 150.0, 270.0),
                         ("shadow", "agent", 151.0, 300.0, 299.0))
        self.assertFalse(any("coveredBy" in st for st in res["stretches"]))
        self.assertTrue(all(r["inGraph"] for r in res["points"] if r["stretchId"] in ("s0", "s1")))

    def test_another_owners_line_in_the_same_place_is_its_own_measurement(self):
        res, _ = _snap(("shadow", "person", 151.0, {}), ("shadow", "agent", 151.0, {}))
        self.assertFalse(any("coveredBy" in st for st in res["stretches"]))


class SourceCalibration(unittest.TestCase):
    def test_the_shipped_file_loads_and_says_what_it_rests_on(self):
        cal = S.load()
        p, a = S.entry("person", "sky", cal), S.entry("agent", "sky", cal)
        self.assertEqual((p["sigmaLinePx"], p["sigmaPointPx"], p["correlationPx"]), (0.89, 0.90, 40.0))
        self.assertEqual((a["sigmaLinePx"], a["sigmaPointPx"], a["correlationPx"]), (2.0, 3.0, 40.0))
        self.assertEqual((p["status"], a["status"]), ("provisional", "set"))
        self.assertEqual({p["factorKind"], a["factorKind"]}, {"uncalibrated"}, "not measured: uncalibrated")
        snap, sky = S.entry("snap", "sky", cal), trace.calibration()["kinds"]["sky"]
        self.assertEqual((snap["status"], snap["factorKind"]), ("measured", "measurement"), "seeds 0 to 2")
        self.assertEqual((snap["sigmaPointPx"], snap["sigmaLinePx"], snap["correlationPx"]),
                         (sky["sigmaPx"], sky["sigmaLinePx"], sky["correlationPx"]), "all from the snap's file")
        with self.assertRaises(KeyError):
            S.entry("snap", "shadow", cal)                      # the snap cannot measure a shadow's edge

    def test_the_defaults_load_whatever_the_agents_figures_are(self):
        # D4 (2026-12-13): the file holds defaults, not a gate; the rule sits in the factor builder
        doc = json.loads(S.CALIBRATION.read_text(encoding="utf-8"))
        doc["sources"]["agent"]["kinds"]["body"]["sigmaPointPx"] = 0.1
        self.assertEqual(S.check(doc)["sources"]["agent"]["kinds"]["body"]["sigmaPointPx"], 0.1)

    def test_a_sigma_the_agent_sets_is_recorded_with_its_reason_and_is_uncalibrated(self):
        cal = S.load()
        why = "the sky edge is hazy on these photos"
        e = S.resolve("agent", "sky", cal, sigma={"sigmaLinePx": 4.0}, sigma_reason=why)
        self.assertEqual((e["sigmaFrom"], e["sigmaReason"], e["factorKind"]), ("agent", why, "uncalibrated"))
        self.assertEqual((e["sigmaLinePx"], e["sigmaPointPx"]), (4.0, S.entry("agent", "sky", cal)["sigmaPointPx"]))
        d = S.resolve("agent", "sky", cal)
        self.assertEqual((d["sigmaFrom"], "sigmaReason" in d), ("calibration", False))
        snap = S.resolve("snap", "sky", cal, sigma={"sigmaPointPx": 0.4}, sigma_reason="a crisp render")
        self.assertEqual((snap["sigmaFrom"], snap["factorKind"]), ("agent", "uncalibrated"),
                         "even the measured snap is uncalibrated once the agent sets its sigma")
        self.assertEqual(S.as_result_row(e, ["photo-01"]),
                         {"source": "agent", "kind": "sky", "sigmaLinePx": 4.0, "sigmaPointPx": e["sigmaPointPx"],
                          "from": "agent", "photos": ["photo-01"], "reason": why})
        table = [{"source": "agent", "kind": "any", "sigmaLinePx": 3.0, "from": "agent", "reason": "all photos"},
                 {"source": "agent", "kind": "sky", "photos": ["photo-02"], "sigmaLinePx": 5.0, "from": "agent",
                  "reason": "photo-02 is backlit"}]
        self.assertEqual(S.pick(table, "agent", "sky", "photo-02")["sigmaLinePx"], 5.0, "the photo's own row first")
        self.assertEqual(S.pick(table, "agent", "sky", "photo-01")["sigmaLinePx"], 3.0)
        self.assertIsNone(S.pick(table, "person", "sky", "photo-01"), "no row: the defaults stand")

    def test_a_sigma_set_without_a_reason_is_refused(self):
        cal = S.load()
        for reason in (None, "", "   "):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, "reason"):
                S.resolve("person", "sky", cal, sigma={"sigmaPointPx": 2.0}, sigma_reason=reason)
        with self.assertRaisesRegex(ValueError, "reason"):
            S.check_sigmas([{"source": "agent", "kind": "sky", "sigmaLinePx": 3.0, "from": "agent"}])
        S.check_sigmas([{"source": "person", "kind": "any", "sigmaLinePx": 0.89, "from": "calibration"}])

    def test_an_agent_or_detector_sigma_at_or_below_a_persons_is_refused_and_the_snap_is_exempt(self):
        cal = S.load()
        person = S.entry("person", "body", cal)
        for source in ("agent", "detector"):
            for field in ("sigmaPointPx", "sigmaLinePx"):
                for value in (person[field], person[field] / 2):
                    sigma = {"sigmaPointPx": 5.0, "sigmaLinePx": 5.0, field: value}
                    with self.subTest(source=source, field=field, value=value), \
                            self.assertRaisesRegex(ValueError, "at or below a person's"):
                        S.resolve(source, "body", cal, sigma=sigma, sigma_reason="test")
            ok = S.resolve(source, "body", cal, sigma={"sigmaPointPx": 5.0, "sigmaLinePx": 5.0}, sigma_reason="t")
            self.assertEqual(ok["sigmaFrom"], "agent")
        S.resolve("snap", "sky", cal, sigma={"sigmaPointPx": 0.1, "sigmaLinePx": 0.1}, sigma_reason="crisp")
        tight = copy.deepcopy(cal)
        tight["sources"]["agent"]["kinds"]["body"]["sigmaPointPx"] = person["sigmaPointPx"]
        with self.assertRaisesRegex(ValueError, "at or below a person's"):
            S.resolve("agent", "body", tight)      # a default at the person's is refused where it is used

    def test_a_missing_kind_or_source_or_an_unknown_status_fails_to_load(self):
        doc = json.loads(S.CALIBRATION.read_text(encoding="utf-8"))
        for change in (lambda d: d["sources"]["person"]["kinds"].pop("contact"),
                       lambda d: d["sources"].pop("snap"),
                       lambda d: d["sources"]["agent"].update(status="guessed"),
                       lambda d: d["sources"]["agent"]["kinds"]["sky"].update(sigmaPointPx=-1)):
            bad = copy.deepcopy(doc)
            change(bad)
            with self.assertRaises(ValueError):
                S.check(bad)

    def test_line_statistics_split_a_lines_shared_offset_from_its_scatter(self):
        rng = np.random.default_rng(4)
        lines = []
        for _ in range(60):
            q = np.c_[np.arange(0, 200, 2.0), np.zeros(100)]
            lines.append((q, rng.normal(0, 1.5) + rng.normal(0, 0.5, len(q))))
        st = S.line_statistics(lines)
        self.assertAlmostEqual(st["sigmaLinePx"], 1.5, delta=0.35)
        self.assertAlmostEqual(st["sigmaPointPx"], 0.5, delta=0.08)
        self.assertLess(st["correlationPx"], 15, "independent scatter: a short length")
        smooth = [(q, np.convolve(e - np.median(e), np.ones(15) / 15 ** 0.5, "same")) for q, e in lines]
        self.assertGreater(S.line_statistics(smooth)["correlationPx"], st["correlationPx"] + 15,
                           "errors that move together over 30 px give a longer length")


class CalibrateSources(unittest.TestCase):
    def test_a_measured_source_is_merged_and_the_agents_model_is_named(self):
        from tools.factortest import calibrate_sources as CSrc
        doc = json.loads(S.CALIBRATION.read_text(encoding="utf-8"))
        fig = {"biasPx": 0.1, "sigmaLinePx": 0.7, "sigmaPointPx": 0.8, "correlationPx": 35.0, "outlierShare": 0.0,
               "points": 400, "lines": 7}
        measured = {"sources": {"person": {k: dict(fig) for k in S.MEASURED_KINDS}}, "from": ["C1-s0-x"],
                    "models": [], "far": []}
        merged = CSrc.merge(doc, measured, None)
        cal = S.check(merged)
        self.assertEqual(cal["sources"]["person"]["status"], "measured", "35 lines: measured")
        self.assertEqual(S.entry("person", "sky", cal)["factorKind"], "measurement")
        self.assertEqual(cal["sources"]["person"]["kinds"]["sky"]["sigmaPointPx"], 0.8)
        self.assertEqual(doc["sources"]["person"]["status"], "provisional", "the input is not changed")
        agent = {"sources": {"agent": {k: dict(fig, sigmaPointPx=3.5) for k in S.MEASURED_KINDS}},
                 "from": ["C1-s0-x"], "models": ["m"], "far": []}
        self.assertEqual(CSrc.merge(doc, agent, None)["sources"]["agent"]["by"], "m")

    def test_a_handoff_photo_name_maps_to_its_camera_only_with_one_render_set(self):
        from tools.factortest import calibrate_sources as CSrc
        cams = {"C1-s0-00": {"number": 1}, "C1-s0-01": {"number": 2}}
        self.assertEqual(CSrc.camera_for("photo-02", cams, 1), "C1-s0-01")
        self.assertEqual(CSrc.camera_for("C1-s0-00", cams, 2), "C1-s0-00")
        with self.assertRaises(SystemExit):
            CSrc.camera_for("photo-02", cams, 2)


if __name__ == "__main__":
    unittest.main()
