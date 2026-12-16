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

    frames = _read(project / "layers/photos/frames-1.json")
    assert frames["frames"] == "1.0"
    item = frames["items"][0]
    assert (item["id"], item["image"], item["w"], item["h"], item["source"]) == ("v1", "frames/v1.jpg", 300, 400, "survey/v1.png")
    assert "principalPointPx" not in item["camera"], "no calibration was given"
    assert "extra" not in item["camera"] and item["camera"]["viewPoint"] == [100.0, -200.0, 50.0], "the survey's own coordinates"
    assert (project / "layers/photos/frames/v1.jpg").is_file()
    assert _read(project / "layers/photos/layer.json")["items"] == [{"id": "f1", "kind": "frames", "file": "frames-1.json"}]


def test_a_drawing_is_looked_at_square_on_with_its_middle_in_the_middle(tmp_path):
    cam = view_camera(PLAN)["orthogonal_camera"]
    # pixel (800, 800) is the picture's middle: x = (800 - axPx) / 2 = 0 m, y = (cPx - 800) / 2 = -150 m
    assert cam["camera_view_point"] == {"x": 0.0, "y": -150.0, "z": 2000.0}
    assert cam["camera_direction"] == {"x": 0.0, "y": 0.0, "z": -1.0} and cam["view_to_world_scale"] == 800.0
    deck = Deck(tmp_path / "repo", title="Plan")
    deck.layer("geo", "The map").frame("plan", _picture(tmp_path / "plan.png", (1600, 1600)), PLAN)
    deck.frame("map", "The map", through=deck.layers["geo"]["plan"], opacity=1.0)
    deck.write()
    assert _read(tmp_path / "repo/project/layers/geo/frames-1.json")["frames"] == "1.1", "a drawing needs frames 1.1"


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
    item = _read(tmp_path / "repo/project/layers/main-flight/frames-2.json")["items"][0]
    cam = item["camera"]
    assert cam["viewPoint"] == [40.0, -50.0, 10.0]
    assert cam["direction"] == [0.0, 1.0, 0.0]
    assert cam["upVector"] == [0.0, 0.0, 1.0]
    assert cam["principalPointPx"] == [150.0, 190.0], "K and a survey camera count pixels alike (corner convention)"
    assert cam["fieldOfView"] == pytest.approx(np.degrees(2 * np.arctan(200 / 500.0)))
    view = _read(tmp_path / "repo/project/views/main-flight-000040.json")
    assert view["title"] == "Main flight, frame 000040"
    assert view["ginnung"]["overlays"][0]["kind"] == "outline"
    with pytest.raises(DuckError, match="not square"):
        deck.run_frames(layer, [{**frames[0], "id": "x", "K": [[500.0, 0, 150], [0, 460.0, 190], [0, 0, 1]]}])


def _ifc(path: Path, names: dict[str, str]) -> Path:
    """A STEP file with one IfcBuildingElementProxy per (GlobalId, name), as a project's model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [f"#{i + 10}=IFCBUILDINGELEMENTPROXY('{gid}',#2,'{name}',$,$,#5,#6,$,$);"
            for i, (gid, name) in enumerate(names.items())]
    rows.append("#99=IFCRELAGGREGATES('3xRelAggregatesId0000a',#2,'Shell',$,#10,(#11));")
    path.write_text("ISO-10303-21;\nDATA;\n" + "\n".join(rows) + "\nENDSEC;\nEND-ISO-10303-21;\n", encoding="utf-8")
    return path


def test_an_element_datum_cannot_resolve_is_refused_with_the_names_that_come_closest(tmp_path):
    """L1 (2026-12-13): an outline named 'Shell' where the model's element is 'Shell_body'; Datum drew nothing."""
    gids = {"0ShellBodyGlobalId000a": "Shell_body", "0PlinthGlobalId000000a": "Plinth",
            "0TwinOneGlobalId00000a": "Twin", "0TwinTwoGlobalId00000a": "Twin"}
    _ifc(tmp_path / "repo/project/models/main/model.ifc", gids)

    def deck_with(refs, anchor=None):
        deck = Deck(tmp_path / "repo", title="Refs", now="2026-12-13T00:00:00Z")
        notes = [outline(refs)] + ([note("here", ref=anchor)] if anchor else [])
        deck.frame("v", "A view", camera=look_at((10, 0, 0), (0, 0, 0)), notes=notes)
        return deck
    with pytest.raises(DuckError, match=r"no element 'Shell'.*'Shell_body'"):
        deck_with(["Shell"]).write()
    with pytest.raises(DuckError, match=r"'Twin' names 2 elements; use a GlobalId"):
        deck_with(["Plinth", "Twin"]).write()
    with pytest.raises(DuckError, match=r"no element 'Plint'"):
        deck_with(["Plinth"], anchor="Plint").write()
    assert deck_with(["Shell_body", "0TwinOneGlobalId00000a"], anchor="Plinth").write()["frames"] == 1
    (tmp_path / "bare").mkdir()
    assert Deck(tmp_path / "bare", title="No model yet").frame("v", "A view", camera=look_at((1, 0, 0), (0, 0, 0)),
                                                               notes=[outline(["Anything"])]) == "v"


def test_a_relative_picture_is_found_once_whether_given_from_the_root_or_the_working_folder(tmp_path, monkeypatch):
    """L1, L3: a picture given as `repo/survey/v1.png` from the working folder was looked for at
    `repo/repo/survey/v1.png`."""
    monkeypatch.chdir(tmp_path)
    _picture(tmp_path / "repo/survey/v1.png")
    deck = Deck("repo", title="Relative", now="2026-12-13T00:00:00Z")
    photos = deck.layer("photos", "The photos")
    photos.frame("a", "survey/v1.png", PERSPECTIVE)             # under the evidence root (the repo)
    photos.frame("b", "repo/survey/v1.png", PERSPECTIVE)        # from the working folder
    with pytest.raises(DuckError, match=r"no picture at .*nope\.png nor at .*nope\.png"):
        photos.frame("c", "survey/nope.png", PERSPECTIVE)
    monkeypatch.chdir(tmp_path / "repo")                        # the deck's own paths do not move with the cwd
    deck.frame("v", "A view", through=photos["a"])
    assert deck.write()["pictures"] == 2


def test_a_rewritten_deck_leaves_no_layer_or_view_it_no_longer_has(tmp_path):
    """L3: rewriting a deck with new layer names left the old layer on disk, and Datum still loaded it."""
    def write(layer_id, frame_ids):
        deck = Deck(tmp_path / "repo", title="Rewrite", now="2026-12-13T00:00:00Z")
        layer = deck.layer(layer_id, "Photos")
        for fid in frame_ids:
            ref = layer.frame(fid, _picture(tmp_path / f"{fid}.png"), PERSPECTIVE)
            deck.frame(f"{layer_id}-{fid}", fid, through=ref)
        deck.write()
    project = tmp_path / "repo/project"
    other = Deck(tmp_path / "repo", name="other", title="Another deck", now="2026-12-13T00:00:00Z")
    other.layer("kept", "Kept").frame("k", _picture(tmp_path / "k.png"), PERSPECTIVE)
    other.frame("kept-k", "kept", through=other.layers["kept"]["k"])
    other.write()
    write("photos", ["v1", "v2"])
    assert (project / "layers/photos/frames-2.json").is_file()
    write("photos", ["v1"])                                     # a frame fewer: its picture and item go
    assert not (project / "layers/photos/frames-2.json").exists() and not (project / "layers/photos/frames/v2.jpg").exists()
    write("survey-photos", ["v1"])                              # renamed: the old layer and views go
    assert not (project / "layers/photos").exists() and not (project / "views/photos-v1.json").exists()
    assert (project / "layers/survey-photos/layer.json").is_file() and (project / "views/survey-photos-v1.json").is_file()
    assert (project / "layers/kept/layer.json").is_file() and (project / "views/kept-k.json").is_file(), \
        "another deck's layers and views stay"


def test_each_picture_is_an_item_of_its_own_so_looking_through_one_shows_no_other_camera(tmp_path):
    """L1, L3: Datum shows the whole frames item a step looks through; with every photo in one item the other
    cameras' frusta were drawn across the photo."""
    deck = Deck(tmp_path / "repo", title="Glyphs", now="2026-12-13T00:00:00Z")
    layer = deck.layer("photos", "The photos")
    for fid in ("v1", "v2", "v3"):
        layer.frame(fid, _picture(tmp_path / f"{fid}.png"), PERSPECTIVE)
    deck.frame("look", "Through v2", through=layer["v2"])
    deck.write()
    project = tmp_path / "repo/project"
    items = _read(project / "layers/photos/layer.json")["items"]
    assert [(i["id"], i["file"]) for i in items] == [("f1", "frames-1.json"), ("f2", "frames-2.json"), ("f3", "frames-3.json")]
    assert [[f["id"] for f in _read(project / f"layers/photos/{i['file']}")["items"]] for i in items] == [["v1"], ["v2"], ["v3"]]
    assert not (project / "layers/photos/frames.json").exists()


def test_a_graph_camera_draws_a_point_on_the_pixel_the_factor_graph_puts_it():
    """``graph_camera`` takes R camera to project (a camera_pose's R, not world to camera); K, the factor graph's
    and the survey camera's pixels are one convention (the top-left pixel's centre at 0.5, 0.5), so no shift."""
    from tools.duck import graph_camera
    from tools.factorgraph import se3
    from tools.survey.camera import camera_from_contract

    a = np.radians(25.0)
    R_world_cam = np.array([[np.cos(a), np.sin(a), 0], [0, 0, -1], [-np.sin(a), np.cos(a), 0]])  # rows: camera axes
    R = R_world_cam.T
    c = np.array([4.0, -30.0, 2.0])
    K = [[800.0, 0.0, 319.5], [0.0, 800.0, 237.25], [0.0, 0.0, 1.0]]
    pts = np.array([[0.0, 0.0, 1.0], [3.0, 2.0, 5.0], [-4.0, 1.0, 0.5]])
    uv, _ = se3.project_points(K, R, c, pts)
    cam = camera_from_contract(graph_camera(R, c, K, (640, 480)))
    assert cam.project(pts) == pytest.approx(uv, abs=1e-6)
