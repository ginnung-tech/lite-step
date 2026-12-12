"""tools/duck: an agent's visual steps written as frames (views, a presentation and frame layers) that Ginnung
Datum plays. What is checked is what a person opening the project depends on: the picture a step looked through,
the notes on its pixels, the camera, and the order of the steps."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tools.duck import Deck, DuckError, Survey, at, circle, column_x, dimension, labels, look_at, note, outline, trace, view_camera
from tools.duck.story import camera_ring, commit, new_repo, survey_frames

PERSPECTIVE = {"kind": "perspective", "viewPoint": [100.0, -200.0, 50.0], "direction": [-0.4, 0.9, 0.1],
               "upVector": [0, 0, 1], "fieldOfView": 40.0, "imageW": 300, "imageH": 400, "extra": "dropped"}
PLAN = {"kind": "ortho", "direction": [0, 0, -1], "up": [0, 1, 0], "pxPerM": 2.0, "k": 1.0, "axPx": 800.0, "cPx": 500.0,
        "imageW": 1600, "imageH": 1600}


def _picture(path: Path, size=(300, 400), colour=(120, 130, 140)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, colour).save(path)
    return path


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_step_is_a_view_that_looks_through_its_picture_with_notes_on_its_pixels(tmp_path):
    deck = Deck(tmp_path / "repo", title="How it was fitted", origin_offset=(10, 20, 0), now="2026-12-10T00:00:00Z")
    photos = deck.layer("photos", "The photos")
    photo = photos.frame("v1", _picture(tmp_path / "v1.png"), PERSPECTIVE, source="survey/v1.png")
    deck.frame("points", "Two points", about="Each circle is a named pixel.", through=photo, opacity=1.0, hide_model=True,
               notes=[circle(px=(10, 20), tone="load"), [note("the tip", px=(10, 20)), note("the base", world=(10, 20, 5))]])
    deck.frame("apart", "Standing back", camera=look_at((110, 20, 0), (10, 20, 0), origin_offset=(10, 20, 0)),
               through=photo, opacity=0.4, show={"cloud": {"pointSizePx": 2}})
    assert deck.write() == {"layers": 1, "pictures": 1, "frames": 2, "presentation": "project/presentations/main.json"}

    project = tmp_path / "repo/project"
    assert _read(project / "presentations/main.json") == {"presentation": "1.0", "title": "How it was fitted",
                                                           "slides": [{"view": "points"}, {"view": "apart"}]}
    view = _read(project / "views/points.json")
    g = view["ginnung"]
    assert g["lookThrough"] == {"layer": "photos", "frame": "v1", "imageOpacity": 1.0}
    assert g["layers"] == {}, "a whole view: nothing else is shown"
    assert [o["at"] for o in g["overlays"]] == [{"layer": "photos", "frame": "v1", "px": [10, 20]},
                                                 {"layer": "photos", "frame": "v1", "px": [10, 20]},
                                                 {"world": [0, 0, 5]}], "pixels name their picture; places are less the origin offset"
    assert "tone" not in g["overlays"][1] and g["overlays"][0]["tone"] == "load"
    assert view["perspective_camera"]["camera_view_point"] == {"x": 90.0, "y": -220.0, "z": 50.0}
    assert view["components"]["visibility"]["default_visibility"] is False
    apart = _read(project / "views/apart.json")
    assert apart["perspective_camera"]["camera_view_point"] == {"x": 100.0, "y": 0.0, "z": 0.0}
    assert apart["ginnung"]["layers"] == {"cloud": {"pointSizePx": 2}} and "components" not in apart

    frames = _read(project / "layers/photos/frames.json")
    assert frames["frames"] == "1.0"
    item = frames["items"][0]
    assert (item["id"], item["image"], item["w"], item["h"], item["source"]) == ("v1", "frames/v1.jpg", 300, 400, "survey/v1.png")
    assert "principalPointPx" not in item["camera"], "no calibration was given"
    assert "extra" not in item["camera"] and item["camera"]["viewPoint"] == [100.0, -200.0, 50.0], "the survey's own coordinates"
    assert (project / "layers/photos/frames/v1.jpg").is_file()
    assert _read(project / "layers/photos/layer.json")["items"] == [{"id": "frames", "kind": "frames", "file": "frames.json"}]


def test_a_drawing_is_looked_at_square_on_with_its_middle_in_the_middle(tmp_path):
    cam = view_camera(PLAN)["orthogonal_camera"]
    # pixel (800, 800) is the picture's middle: x = (800 - axPx) / 2 = 0 m, y = (cPx - 800) / 2 = -150 m
    assert cam["camera_view_point"] == {"x": 0.0, "y": -150.0, "z": 2000.0}
    assert cam["camera_direction"] == {"x": 0.0, "y": 0.0, "z": -1.0} and cam["view_to_world_scale"] == 800.0
    deck = Deck(tmp_path / "repo", title="Plan")
    deck.layer("geo", "The map").frame("plan", _picture(tmp_path / "plan.png", (1600, 1600)), PLAN)
    deck.frame("map", "The map", through=deck.layers["geo"]["plan"], opacity=1.0)
    deck.write()
    assert _read(tmp_path / "repo/project/layers/geo/frames.json")["frames"] == "1.1", "a drawing needs frames 1.1"


def test_what_datum_would_refuse_is_refused_when_the_frame_is_written(tmp_path):
    deck = Deck(tmp_path / "repo", title="t")
    photo = deck.layer("photos", "p").frame("v1", _picture(tmp_path / "v1.png"), PERSPECTIVE)
    with pytest.raises(DuckError, match=r"outside the 300 x 400 picture"):
        deck.frame("a", "A", through=photo, notes=[note("off the edge", px=(301, 5))])
    with pytest.raises(DuckError, match="needs a picture"):
        deck.frame("b", "B", camera=look_at((1, 1, 1), (0, 0, 0)), notes=[circle(px=(1, 1))])
    with pytest.raises(DuckError, match="give a camera or a picture"):
        deck.frame("c", "C")
    deck.frame("d", "D", through=photo)
    with pytest.raises(DuckError, match="already in the deck"):
        deck.frame("d", "D again", through=photo)
    with pytest.raises(DuckError, match="already has a frame"):
        deck.layers["photos"].frame("v1", tmp_path / "v1.png", PERSPECTIVE)
    with pytest.raises(DuckError, match="already has a frame"):
        deck.layers["photos"].frame("v1", Image.new("RGB", (300, 400)), PERSPECTIVE)
    calibrated = deck.layers["photos"].frame("v3", tmp_path / "v1.png", dict(PERSPECTIVE, principalPointPx=[100, 200], distortion=[0.1, 0, 0, 0]))
    assert calibrated.camera["principalPointPx"] == [100, 200] and calibrated.camera["distortion"] == [0.1, 0, 0, 0], "the calibration is kept"
    with pytest.raises(DuckError, match="perspective or ortho"):
        deck.layers["photos"].frame("v2", tmp_path / "v1.png", {"kind": "fisheye"})
    with pytest.raises(DuckError, match="1 to 200 characters"):
        note("x" * 201, world=(0, 0, 0))
    assert dimension((0, 0, 0), (0, 0, 3), "{m} m up")["to"] == {"world": [0, 0, 3]}


def test_labels_stand_in_a_column_in_the_order_given_each_tied_to_its_place():
    out = labels([("top", at(px=(5, 10)), "load"), ("middle", at(px=(5, 200))), ("bottom", at(world=(0, 0, 0)))], x=0.7)
    assert [o["kind"] for o in out] == ["circle", "line", "callout"] * 3
    words = [o for o in out if o["kind"] == "callout"]
    assert [(w["text"], w["at"]["screen"]) for w in words] == [("top", [0.7, 0.08]), ("middle", [0.7, 0.5]), ("bottom", [0.7, 0.92])]
    lines = [o for o in out if o["kind"] == "line"]
    assert lines[0]["from"] == {"px": [5, 10]} and lines[0]["to"]["screen"][1] == 0.08 and lines[0]["tone"] == "load"
    assert lines[2]["from"] == {"world": [0, 0, 0]}
    assert column_x(PERSPECTIVE) == pytest.approx(0.5 + (300 / 400) / (16 / 9) / 2 + 0.012, abs=1e-4), "beside a portrait picture"
    assert column_x({"imageW": 1600, "imageH": 900}) == 0.76, "over a picture that fills the screen"


def _survey(root: Path) -> Path:
    s = root / "trial/survey"
    _picture(s / "sources/v1.png")
    _picture(s / "fit/v1-v1.png", colour=(200, 0, 0))
    ink = Image.new("L", (300, 400), 0)
    for x in range(50, 250):
        ink.putpixel((x, 100), 1)
    (s / "ink").mkdir(parents=True)
    ink.save(s / "ink/v1.png")
    (s / "sources.json").write_text(json.dumps({"sources": [{"id": "v1", "file": "sources/v1.png", "title": "North side"}]}), encoding="utf-8")
    cams = [{"source": "v1", "version": 1, "gate": "refused", "reason": "Two points, both on one edge.", "overlay": "fit/v1-v1.png",
             "camera": dict(PERSPECTIVE, fieldOfView=55.0)},
            {"source": "v1", "version": 2, "gate": "passed", "reason": "Four points.", "residualMm": 420.0, "camera": PERSPECTIVE,
             "controlPoints": [{"px": [150, 300], "world": [0, 0, 0], "note": "base"}, {"px": [150, 20], "world": [0, 0, 90], "note": "tip"}]}]
    (s / "cameras.json").write_text(json.dumps({"cameras": cams}), encoding="utf-8")
    return root / "trial"


def test_a_survey_source_becomes_the_steps_taken_with_it_in_order(tmp_path):
    trial = _survey(tmp_path)
    survey = Survey(trial)
    assert survey.best("v1")["version"] == 2, "the latest camera that passed its gate"
    deck = Deck(tmp_path / "repo", title="t", evidence_root=trial)
    made = survey_frames(deck, survey, "v1", pictures=deck.layer("pictures", "p"), fits=deck.layer("fits", "f"),
                         inks=deck.layer("edges", "e"), shapes=deck.layer("shapes", "never given a picture"))
    camera_ring(deck, survey, ["v1"], eye=(0, 0, 900), target=(0, 0, 0))
    assert deck.write()["layers"] == 3 and not (tmp_path / "repo/project/layers/shapes").exists(), "a layer with no picture is not written"
    assert made == ["v1-evidence", "v1-points", "v1-camera-v1", "v1-camera", "v1-mask"]
    views = tmp_path / "repo/project/views"
    assert _read(views / "v1-evidence.json")["ginnung"]["overlays"] == [], "the picture as it came in, nothing on it"
    points = _read(views / "v1-points.json")["ginnung"]["overlays"]
    assert [o["text"] for o in points if o["kind"] == "callout"] == ["tip: (0.0, 0.0, 90.0) m", "base: (0.0, 0.0, 0.0) m"], "top of the picture first"
    refused = _read(views / "v1-camera-v1.json")
    assert refused["title"] == "Camera 1: refused" and refused["about"].startswith("survey/cameras.json, gate refused: Two points, both on one edge.")
    assert refused["ginnung"]["lookThrough"]["layer"] == "fits" and refused["perspective_camera"]["field_of_view"] == 55.0
    frozen = _read(views / "v1-camera.json")
    assert "residualMm 420.0" in frozen["about"]
    misses = [o for o in frozen["ginnung"]["overlays"] if o["kind"] == "line"]
    from tools.survey.camera import camera_from_contract
    seen = misses[0]["from"]["world"]                       # the named pixel as a place on its ray: marks are 3D
    cam = camera_from_contract(Survey(trial).best("v1")["camera"])
    assert np.allclose(cam.project([seen])[0], [150, 300], atol=1e-6) and misses[0]["to"] == {"world": [0, 0, 0]}, \
        "from the named pixel to where the model has the point"
    with Image.open(tmp_path / "repo/project/layers/edges/frames/v1.jpg") as inked:
        on, off = inked.getpixel((150, 100)), inked.getpixel((150, 300))
    assert on[2] > 200 and max(off) < 100, "the mask's edge is bright on the dimmed photo"
    ring = _read(views / "cameras.json")["ginnung"]["overlays"]
    assert {"world": [100.0, -200.0, 50.0]} in [o.get("at") for o in ring]


def test_a_new_repo_holds_the_model_as_given_and_leaves_other_folders_alone(tmp_path):
    ifc = tmp_path / "m.ifc"
    ifc.write_text("ISO-10303-21;\n", encoding="utf-8")
    repo = new_repo(tmp_path / "repo", project_id="P0001", name="Trial", ifc=ifc)
    assert (repo / "project/models/main/model.ifc").read_text(encoding="utf-8") == "ISO-10303-21;\n"
    assert _read(repo / "project/scene.json")["items"][0]["source"] == {"kind": "ifc"}
    assert _read(repo / "ginnung.json")["projectId"] == "P0001" and (repo / ".git").is_dir()
    assert new_repo(repo, project_id="P0001", name="Trial", ifc=ifc) == repo, "again over its own repo"
    ifc.write_text("ISO-10303-21;\r", encoding="utf-8")       # another model of the same size
    new_repo(repo, project_id="P0001", name="Trial", ifc=ifc)
    assert (repo / "project/models/main/model.ifc").read_bytes() == ifc.read_bytes(), "a changed IFC replaces the old one"
    other = tmp_path / "notes"
    other.mkdir()
    (other / "todo.txt").write_text("x", encoding="utf-8")
    with pytest.raises(DuckError, match="not a project"):
        new_repo(other, project_id="P0002", name="x", ifc=ifc)


def test_a_repo_is_only_made_for_an_id_datum_reads_and_is_opened_at_its_commit(tmp_path):
    ifc = tmp_path / "m.ifc"
    ifc.write_text("ISO-10303-21;\n", encoding="utf-8")
    for bad in ("P-FACTORGRAPH", "p0001", ""):
        with pytest.raises(DuckError, match="project id"):
            new_repo(tmp_path / f"r-{bad or 'empty'}", project_id=bad, name="x", ifc=ifc)
    repo = new_repo(tmp_path / "repo", project_id="P9001", name="Trial", ifc=ifc)
    sha = commit(repo, "the deck")
    assert sha and len(sha) == 40
    assert commit(repo, "again") is None, "nothing changed, nothing committed"
    (repo / "project/scene.json").write_text("{}", encoding="utf-8")
    assert commit(repo, "changed") not in (None, sha)


def test_a_circle_can_stand_on_the_screen():
    assert circle(screen=[0.8, 0.5])["at"] == {"screen": [0.8, 0.5]}
    with pytest.raises(DuckError):
        circle(screen=[0.8, 0.5], px=[1, 2])


def test_sources_whose_ids_read_alike_or_run_long_keep_frames_of_their_own(tmp_path, monkeypatch):
    trial = _survey(tmp_path)
    s = trial / "survey"
    long_id = "x" * 56
    sources = [{"id": i, "file": "sources/v1.png"} for i in ("a_b", "a-b", long_id)]
    (s / "sources.json").write_text(json.dumps({"sources": sources}), encoding="utf-8")
    (s / "cameras.json").write_text(json.dumps({"cameras": [{"source": i["id"], "version": 1, "gate": "passed", "camera": PERSPECTIVE}
                                                              for i in sources]}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    survey = Survey("trial")                                  # a relative folder, as the README writes it
    deck = Deck(tmp_path / "repo", title="t", evidence_root="trial")
    pictures = deck.layer("pictures", "p")
    made = [survey_frames(deck, survey, i["id"], pictures=pictures)[0] for i in sources]
    assert made[0] == "a-b-evidence" and made[1].startswith("a-b-") and made[1] != made[0]
    assert len(set(made)) == 3 and all(len(m) <= 63 for m in made)
    deck.write()


def test_a_round_is_shown_through_the_camera_it_used_and_never_as_a_crop(tmp_path):
    trial = _survey(tmp_path)
    s = trial / "survey"
    for shot, crop in (("whole", [0, 0, 300, 400]), ("half", [0, 0, 150, 200])):     # the half has the whole's shape
        (s / "rounds/3/shots").mkdir(parents=True, exist_ok=True)
        (s / "rounds/3/overlays").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (150, 200), (0, 160, 0)).save(s / f"rounds/3/overlays/{shot}.webp")
        (s / f"rounds/3/shots/{shot}.json").write_text(json.dumps(
            {"shot": shot, "source": "v1", "cameraVersion": 1, "f1": 0.8, "precision": 0.9, "recall": 0.7, "groups": []}), encoding="utf-8")
    shots = [{"id": "half", "source": "v1", "cropPx": [0, 0, 150, 200]}, {"id": "whole", "source": "v1", "cropPx": [0, 0, 300, 400]}]
    (s / "shots.json").write_text(json.dumps({"version": "1.0", "shots": shots}), encoding="utf-8")
    survey = Survey(trial)
    deck = Deck(tmp_path / "repo", title="t", evidence_root=trial)
    made = survey_frames(deck, survey, "v1", pictures=deck.layer("pictures", "p"), rounds=deck.layer("rounds", "r"), history=False)
    deck.write()
    assert made[-1] == "v1-round"
    frames = _read(tmp_path / "repo/project/layers/rounds/frames.json")["items"]
    assert [f["source"] for f in frames] == ["survey/rounds/3/overlays/whole.webp"], "the crop is left out"
    assert frames[0]["camera"]["fieldOfView"] == 55.0, "camera 1, which the round used, not the camera frozen later"
    assert _read(tmp_path / "repo/project/views/v1-round.json")["perspective_camera"]["field_of_view"] == 55.0


def test_a_shape_findings_note_says_what_the_record_says_and_stands_where_the_record_put_it(tmp_path):
    from tools.duck.story import finding_notes

    doc = {"source": "v1", "cameraVersion": 2, "overlay": "shape/v1-v2.png", "iou": 0.6541, "toleranceMm": 715.8, "mmPerPx": [477.17, 477.17],
           "sides": {"left": "north (+Y)", "right": "south (-Y)"},
           "bands": [{"rowsPx": [100, 104], "picture": [80, 220], "model": [120, 200], "outMm": [-19000.0, -9500.0]},
                     {"rowsPx": [104, 108], "picture": [80, 240], "model": [120, 200], "outMm": [-19000.0, -19000.0]},
                     {"rowsPx": [300, 304], "picture": [60, 260], "model": None},
                     {"rowsPx": [304, 308], "picture": [70, 250], "model": None}],
           "findings": [
               {"kind": "falls_short", "side": "south (-Y)", "rowsPx": [100, 108], "meanMm": -14250.0, "maxMm": -19000.0, "errorM2": 50.0},
               {"kind": "missing", "rowsPx": [300, 308], "areaM2": 735.45, "errorM2": 735.45},
               {"kind": "sticks_out", "side": "north (+Y)", "rowsPx": [10, 20], "meanMm": 954.0, "maxMm": 954.0, "errorM2": 9.0}]}
    notes, drawn, total = finding_notes(doc, PERSPECTIVE)
    assert (drawn, total) == (2, 3), "the finding no band places is counted and left off"
    words = [n["text"] for n in notes if n["kind"] == "callout"]
    assert words == ["falls short, south (-Y), rows 100-108: mean 14250 mm, at most 19000 mm (bar: rows 104-108)",
                     "missing, rows 300-308: 735.45 m2 in the picture only"]
    bar = notes[0]
    assert (bar["from"], bar["to"]) == ({"px": [200, 106.0]}, {"px": [240, 106.0]}), "model edge to picture edge, in the band at its most, on the finding's side"
    leaders = [n for n in notes[1:] if n["kind"] == "line"]
    assert [l["from"] for l in leaders] == [{"px": [240, 106.0]}, {"px": [160.0, 306.0]}], "the area finding stands mid its middle band"
    assert not [n for n in notes if n["kind"] == "callout" and "0 mm" in n["text"].split(":")[1][:8]], "no measure is made up for an area finding"
    past = dict(doc, bands=[{"rowsPx": [380, 395], "picture": [60, 260], "model": None}, {"rowsPx": [395, 420], "picture": [60, 260], "model": None}],
                findings=[{"kind": "missing", "rowsPx": [380, 420], "areaM2": 5.0, "errorM2": 5.0}])
    leader = [n for n in finding_notes(past, PERSPECTIVE)[0] if n["kind"] == "line"][0]
    assert leader["from"] == {"px": [160.0, 397.5]}, "a last band that runs past the picture's bottom is placed by the part inside it"

    trial = _survey(tmp_path)
    (trial / "survey/shape").mkdir()
    _picture(trial / "survey/shape/v1-v2.png", colour=(120, 120, 120))
    (trial / "survey/shape/v1-v2.json").write_text(json.dumps(doc), encoding="utf-8")
    deck = Deck(tmp_path / "repo", title="t", evidence_root=trial)
    made = survey_frames(deck, Survey(trial), "v1", pictures=deck.layer("pictures", "p"), shapes=deck.layer("shapes", "s"), history=False)
    deck.write()
    view = _read(tmp_path / "repo/project/views/v1-shape.json")
    assert "v1-shape" in made and view["title"] == "Outline against outline: IoU 0.6541"
    assert view["about"].startswith("From survey/shape/v1-v2.json.") and "2 of 3 findings drawn" in view["about"]


def test_measured_evidence_is_written_as_places_of_the_world_and_the_models_own_outline(tmp_path):
    """native-control 0.47: a photo's edge lifted onto the model is a trace of world places (less the origin offset,
    as every world note), coloured by how far it lies from the model; the model's outline is Datum's own, by ref."""
    deck = Deck(tmp_path / "repo", title="The tube against photo 3", origin_offset=(100, 200, 10), now="2026-12-12T00:00:00Z")
    edge = [(101.0, 202.0, 15.0), (102.0, 203.0, 16.0), (103.0, 203.5, 16.5)]
    deck.frame("edge", "The photo's edge against the model", camera=look_at((150, 250, 40), (100, 200, 10), origin_offset=(100, 200, 10)),
               notes=[outline(["tube:main"], text="the model"),
                      trace(edge, values=[0.4, 2.0, 3.5], range=(1, 3), closed=True, tone="result", width_px=3)])
    deck.write()
    ov = _read(tmp_path / "repo/project/views/edge.json")["ginnung"]["overlays"]
    assert ov[0] == {"id": "n1", "kind": "outline", "refs": ["tube:main"], "tone": "result", "text": "the model"}
    assert ov[1] == {"id": "n2", "kind": "trace", "points": [[1.0, 2.0, 5.0], [2.0, 3.0, 6.0], [3.0, 3.5, 6.5]],
                     "tone": "result", "closed": True, "values": [0.4, 2.0, 3.5], "range": [1.0, 3.0], "unit": "px",
                     "widthPx": 3.0}


def test_a_trace_without_values_is_drawn_in_its_tone_and_a_bad_one_is_refused_before_it_is_written():
    plain = trace([(0, 0, 0), (1, 0, 0)])
    assert plain == {"kind": "trace", "points": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], "tone": "neutral"}
    for bad, why in [(lambda: trace([(0, 0, 0)]), "2 to 20000"),
                     (lambda: trace([(0, 0, 0), (1, 0)]), "2 to 20000"),
                     (lambda: trace([(0, 0, 0), (1, 0, 0)], values=[1.0]), "one per point"),
                     (lambda: trace([(0, 0, 0), (1, 0, 0)], values=[1, 2], range=(3, 1)), "hi above lo"),
                     (lambda: trace([(0, 0, 0), (1, 0, 0)], values=[1, 2], unit="mm"), "px or m"),
                     (lambda: trace([(0, 0, 0), (1, 0, 0)], width_px=0), "0.5 to 32")]:
        with pytest.raises(DuckError, match=why):
            bad()


def test_an_outline_names_its_elements_once_each():
    assert outline(["a", "b"]) == {"kind": "outline", "refs": ["a", "b"], "tone": "result"}
    assert outline(["a"], width_px=4, tone="warning")["widthPx"] == 4.0
    for refs in ([], ["a", "a"], [str(i) for i in range(201)]):
        with pytest.raises(DuckError, match="1 to 200 different"):
            outline(refs)


def test_a_named_subject_is_outlined_wherever_the_model_shows_over_a_picture(tmp_path):
    """A pale model over a pale photo is not to be seen: with the subject named, its outline is drawn by default."""
    deck = Deck(tmp_path / "repo", title="Over the photos", now="2026-12-12T00:00:00Z")
    photo = deck.layer("photos", "The photos").frame("v1", _picture(tmp_path / "v1.png"), PERSPECTIVE)
    deck.frame("before", "Before the subject is named", through=photo, opacity=0.5)
    deck.subject(["Shell", "Plinth"])
    deck.frame("over", "The model over the photo", through=photo, opacity=0.5, notes=[note("the tip", px=(10, 20))])
    deck.frame("own", "With an outline of its own", through=photo, opacity=0.5, notes=[outline(["Shell"], tone="load")])
    deck.frame("alone", "The photo alone", through=photo, opacity=1.0, hide_model=True)
    deck.write()
    views = tmp_path / "repo/project/views"
    kinds = lambda name: [(o["kind"], o.get("refs"), o.get("tone")) for o in _read(views / f"{name}.json")["ginnung"]["overlays"]]  # noqa: E731
    assert kinds("before") == []
    assert kinds("over") == [("outline", ["Shell", "Plinth"], "result"), ("callout", None, None)]
    assert _read(views / "over.json")["ginnung"]["overlays"][0]["widthPx"] == 3.0
    assert kinds("own") == [("outline", ["Shell"], "load")]
    assert kinds("alone") == []


def test_a_video_run_gives_one_step_per_chosen_frame_through_its_solved_camera(tmp_path):
    deck = Deck(tmp_path / "repo", title="The flight", now="2026-12-12T00:00:00Z")
    deck.subject(["Shell"])
    layer = deck.layer("main-flight", "The main flight", kind="video")
    R = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]            # looking +y, upright
    K = [[500.0, 0.0, 150.0], [0.0, 500.0, 190.0], [0.0, 0.0, 1.0]]
    frames = [{"id": f"{i:06d}", "picture": _picture(tmp_path / f"{i:06d}.png"), "R": R, "c": [float(i), -50.0, 10.0],
               "K": K, "size": (300, 400)} for i in (0, 40)]
    ids = deck.run_frames(layer, frames, title="Main flight, frame {id}")
    deck.write()
    assert ids == ["main-flight-000000", "main-flight-000040"]
    item = _read(tmp_path / "repo/project/layers/main-flight/frames.json")["items"][1]
    cam = item["camera"]
    assert cam["viewPoint"] == [40.0, -50.0, 10.0]
    assert cam["direction"] == [0.0, 1.0, 0.0]
    assert cam["upVector"] == [0.0, 0.0, 1.0]
    assert cam["principalPointPx"] == [150.0, 190.0]
    assert cam["fieldOfView"] == pytest.approx(np.degrees(2 * np.arctan(200 / 500.0)))
    view = _read(tmp_path / "repo/project/views/main-flight-000040.json")
    assert view["title"] == "Main flight, frame 000040"
    assert view["ginnung"]["overlays"][0]["kind"] == "outline"
    with pytest.raises(DuckError, match="not square"):
        deck.run_frames(layer, [{**frames[0], "id": "x", "K": [[500.0, 0, 150], [0, 460.0, 190], [0, 0, 1]]}])
