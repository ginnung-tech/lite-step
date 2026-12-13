"""tools/survey intake: pictures taken into a survey, fitted, shown back, or asked about.

The model is a column and a beam; the "screenshots" are rendered from it, so the right camera is known.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
cv2 = pytest.importorskip("cv2")
# the ray caster needs no extra package: without embreex or Open3D it casts rays with NumPy

from tools.survey import PerspectiveCamera  # noqa: E402
from tools.survey.__main__ import main  # noqa: E402
from tools.survey.raycast import Raycaster  # noqa: E402
from tools.survey.intake import (  # noqa: E402
    IntakeError, add_source, camera_from_bcfv, camera_to_bcf, fit_points, fit_viewer, write_index,
)
from tools.survey.scene import Scene  # noqa: E402

NOW = "2026-11-24T21:00:00Z"
W, H = 320, 240


def box(x0, y0, z0, x1, y1, z1):
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=np.float32)
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
         [1, 5, 7], [1, 7, 3]]
    return v, np.array(f, dtype=np.int32)


def scene() -> Scene:
    return Scene.from_meshes([
        ("G-COL", "member:column", "IfcColumn", *box(-0.5, -0.5, 0.0, 0.5, 0.5, 10.0)),
        ("G-BEAM", "member:beam", "IfcBeam", *box(-6.0, -0.5, 10.0, 6.0, 0.5, 11.0)),
    ])


CAM = PerspectiveCamera.look_at((14.0, -22.0, 9.0), (0.0, 0.0, 6.0), 45.0, W, H)


def screenshot(tmp: Path, cam=CAM, name="grab.png") -> Path:
    """What our viewer would show: the model in grey on a flat background."""
    hit = Raycaster(scene()).render(cam).hit
    img = np.full((cam.image_h, cam.image_w, 3), 235, dtype=np.uint8)
    img[hit] = (120, 110, 100)
    p = tmp / name
    p.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(p), img)
    return p


def table(tmp: Path, name: str) -> dict:
    return json.loads((tmp / "survey" / name).read_text(encoding="utf-8"))


def test_a_picture_is_copied_hashed_and_listed_once(tmp_path):
    pic = screenshot(tmp_path)
    a = add_source(tmp_path, pic, kind="photo", title="Site photo", now=NOW, added_by="person")
    b = add_source(tmp_path, pic, kind="photo", title="Again", now=NOW)
    assert a == b and a["id"] == "grab" and a["file"] == "sources/grab.png"
    assert (tmp_path / "survey" / a["file"]).read_bytes() == pic.read_bytes()
    other = screenshot(tmp_path, PerspectiveCamera.look_at((20.0, 5.0, 4.0), (0, 0, 5), 40.0, W, H), "sub/grab.png")
    c = add_source(tmp_path, other, kind="photo", title="Another", now=NOW)
    assert c["id"] == "grab-2" and c["sha256"] != a["sha256"]
    assert [s["id"] for s in table(tmp_path, "sources.json")["sources"]] == ["grab", "grab-2"]


def test_a_viewer_screenshot_needs_its_camera_and_a_kind_must_be_known(tmp_path):
    pic = screenshot(tmp_path)
    with pytest.raises(IntakeError, match="viewer's camera"):
        add_source(tmp_path, pic, kind="viewer_screenshot", title="x", now=NOW)
    with pytest.raises(IntakeError, match="kind"):
        add_source(tmp_path, pic, kind="hologram", title="x", now=NOW)


def test_a_viewer_screenshot_fits_by_its_own_camera_and_is_shown_back(tmp_path):
    pic = screenshot(tmp_path)
    src = add_source(tmp_path, pic, kind="viewer_screenshot", title="My view", now=NOW, added_by="person",
                     viewer_camera=CAM.to_contract())
    r = fit_viewer(tmp_path, src["id"], scene(), now=NOW)
    assert r["fit"] == "passed" and r["cameraVersion"] == 1 and r["modelPxWithin2px"] > 0.99
    assert (tmp_path / "survey" / r["overlay"]).is_file()
    cam = table(tmp_path, "cameras.json")["cameras"][0]
    assert cam["method"] == "viewer" and cam["gate"] == "passed" and cam["overlay"] == r["overlay"]
    assert set(cam["agreement"]) == {"tolPx", "modelWithinPx", "sourceWithinPx", "outlineWithinPx"}
    assert not (tmp_path / "survey" / "questions").exists()
    assert r["bcfCamera"]["perspective_camera"]["field_of_view"] == pytest.approx(45.0)


def test_a_screenshot_whose_camera_is_wrong_fails_and_asks_never_guesses(tmp_path):
    turned = PerspectiveCamera.look_at((14.0, -22.0, 9.0), (4.0, 0.0, 6.0), 45.0, W, H)
    pic = screenshot(tmp_path, turned)  # the picture was taken through a different camera than it claims
    src = add_source(tmp_path, pic, kind="viewer_screenshot", title="x", now=NOW, viewer_camera=CAM.to_contract())
    r = fit_viewer(tmp_path, src["id"], scene(), now=NOW)
    assert r["fit"] == "failed" and r["modelPxWithin2px"] < 0.8
    cam = table(tmp_path, "cameras.json")["cameras"][0]
    assert cam["gate"] == "failed" and cam["camera"]["viewPoint"] == CAM.to_contract()["viewPoint"]
    q = json.loads((tmp_path / "survey/questions/q-align-grab.json").read_text(encoding="utf-8"))
    assert q["kind"] == "align" and q["source"] == "grab" and q["points"] == 4


def test_the_picture_size_wins_over_the_cameras(tmp_path):
    pic = screenshot(tmp_path)
    claimed = dict(CAM.to_contract(), imageW=999, imageH=999)
    src = add_source(tmp_path, pic, kind="viewer_screenshot", title="x", now=NOW, viewer_camera=claimed)
    r = fit_viewer(tmp_path, src["id"], scene(), now=NOW)
    cam = table(tmp_path, "cameras.json")["cameras"][0]["camera"]
    assert (cam["imageW"], cam["imageH"]) == (W, H) and r["fit"] == "passed"


def corners():
    return [[x, y, z] for x, y, z in [(-6, -0.5, 10), (6, -0.5, 10), (-6, -0.5, 11), (6, -0.5, 11),
                                      (-0.5, -0.5, 0), (0.5, -0.5, 0), (6, 0.5, 11), (-0.5, 0.5, 0)]]


def test_control_points_fit_a_photo_and_a_refit_is_a_new_version(tmp_path):
    pic = screenshot(tmp_path)
    src = add_source(tmp_path, pic, kind="photo", title="Photo", now=NOW)
    pts = [{"px": CAM.project([w])[0].tolist(), "world": w, "by": "surveyor"} for w in corners()]
    r = fit_points(tmp_path, src["id"], pts, now=NOW, scene=scene())
    assert r["fit"] == "passed" and r["residualMm"] < 5 and r["modelPxWithin2px"] > 0.95
    assert (tmp_path / "survey" / r["overlay"]).is_file()
    pts[0]["px"] = [pts[0]["px"][0] + 60, pts[0]["px"][1]]  # one point clicked badly
    r2 = fit_points(tmp_path, src["id"], pts, now=NOW)
    assert r2["cameraVersion"] == 2 and r2["fit"] == "failed"
    assert [c["version"] for c in table(tmp_path, "cameras.json")["cameras"]] == [1, 2]
    assert (tmp_path / "survey/questions/q-align-grab.json").is_file()


def test_bcf_viewpoint_cameras_read_and_write(tmp_path):
    bcfv = """<?xml version="1.0"?><VisualizationInfo Guid="a"><PerspectiveCamera>
      <CameraViewPoint><X>14</X><Y>-22</Y><Z>9</Z></CameraViewPoint>
      <CameraDirection><X>-0.5</X><Y>0.8</Y><Z>-0.1</Z></CameraDirection>
      <CameraUpVector><X>0</X><Y>0</Y><Z>1</Z></CameraUpVector>
      <FieldOfView>60</FieldOfView></PerspectiveCamera></VisualizationInfo>"""
    cam = camera_from_bcfv(bcfv, 1280, 720)
    assert cam["viewPoint"] == [14.0, -22.0, 9.0] and cam["fieldOfView"] == 60.0 and cam["imageW"] == 1280
    back = camera_to_bcf(cam)["perspective_camera"]
    assert back["camera_view_point"] == {"x": 14.0, "y": -22.0, "z": 9.0}
    assert back["aspect_ratio"] == pytest.approx(1280 / 720)
    with pytest.raises(IntakeError, match="PerspectiveCamera"):
        camera_from_bcfv('<VisualizationInfo><OrthogonalCamera/></VisualizationInfo>', 10, 10)


def test_the_index_lists_heimdals_files_not_the_rounds(tmp_path):
    pic = screenshot(tmp_path)
    add_source(tmp_path, pic, kind="photo", title="Photo", now=NOW)
    (tmp_path / "survey/rounds/1").mkdir(parents=True)
    (tmp_path / "survey/rounds/1/round.json").write_text("{}")
    idx = write_index(tmp_path, now=NOW)
    paths = [f["path"] for f in idx["files"]]
    assert paths == ["sources.json", "sources/grab.png"]
    import hashlib
    assert idx["files"][1]["sha256"] == hashlib.sha256(pic.read_bytes()).hexdigest()
    assert table(tmp_path, "index.json") == idx


def test_the_cli_takes_text_in_without_fitting_and_says_why_it_refuses(tmp_path, capsys):
    note = tmp_path / "brief.txt"
    note.write_text("The arches stand on pedestals.", encoding="utf-8")
    assert main(["add", "--workdir", str(tmp_path), "--picture", str(note), "--kind", "text", "--title", "Brief"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["fit"] == "not_a_picture" and out["id"] == "brief"
    assert table(tmp_path, "sources.json")["sources"][0]["convention"] == "none"
    pic = screenshot(tmp_path)
    assert main(["add", "--workdir", str(tmp_path), "--picture", str(pic), "--kind", "viewer_screenshot",
                 "--title", "x"]) == 2
    assert "viewer's camera" in json.loads(capsys.readouterr().out)["error"]
    assert main(["index", "--workdir", str(tmp_path)]) == 0


def test_no_path_leaves_the_working_directory(tmp_path, capsys):
    wd = tmp_path / "wd"
    pic = screenshot(wd)
    add_source(wd, pic, kind="photo", title="Photo", now=NOW)
    sources = json.loads((wd / "survey/sources.json").read_text(encoding="utf-8"))
    sources["sources"][0]["file"] = "../../outside.png"  # a sources.json edited by hand, or by a confused agent
    (wd / "survey/sources.json").write_text(json.dumps(sources), encoding="utf-8")
    screenshot(tmp_path, name="outside.png")
    pts = [{"px": CAM.project([w])[0].tolist(), "world": w, "by": "surveyor"} for w in corners()]
    with pytest.raises(IntakeError, match="outside"):
        fit_points(wd, "grab", pts, now=NOW)
    assert main(["add", "--workdir", str(wd), "--picture", str(tmp_path / "outside.png"), "--kind", "photo",
                 "--title", "x"]) == 2
    assert "outside" in json.loads(capsys.readouterr().out)["error"]


def test_heimdal_is_the_default_author_and_the_older_name_is_still_read(tmp_path):
    """Contract survey 1.3: the Surveyor is named Heimdal; files written before keep `surveyor`."""
    pic = screenshot(tmp_path)
    src = add_source(tmp_path, pic, kind="photo", title="Photo", now=NOW)
    pts = [{"px": CAM.project([w])[0].tolist(), "world": w} for w in corners()]
    pts[0]["by"] = "surveyor"
    fit_points(tmp_path, src["id"], pts, now=NOW, scene=scene())
    cam = table(tmp_path, "cameras.json")["cameras"][-1]
    by = [cp["by"] for cp in (cam.get("controlPoints") or cam.get("registration", {}).get("controlPoints", []))]
    assert by and by[0] == "surveyor" and set(by[1:]) == {"heimdal"}


def test_a_fit_failed_on_its_mean_alone_names_the_gate_it_missed(tmp_path):
    """E6 runs 5 and 6 (2026-12-01): every photo's fit failed, and a fit that missed only the mean was recorded as
    "N control points, PnP; mean X px", which reads like a pass. A model whose sizes are a few percent off the
    photo puts the points a few pixels off: no one point is the doubt, and the mean misses the gate."""
    pic = screenshot(tmp_path)
    src = add_source(tmp_path, pic, kind="photo", title="Photo", now=NOW)
    world = corners()
    # the photo's beam is twice the model's (a size the first build guessed): PnP cannot absorb it, ~6 px mean
    px = CAM.project([[x * 2.0 if abs(x) == 6 else x, y, z] for x, y, z in world])
    pts = [{"px": p.tolist(), "world": w} for p, w in zip(px, world)]
    r = fit_points(tmp_path, src["id"], pts, now=NOW)
    cam = table(tmp_path, "cameras.json")["cameras"][-1]
    assert r["fit"] == "failed"
    assert cam["gate"] == "failed"
    assert "over the 4 px gate" in cam["reason"], cam["reason"]
    assert "disagrees" not in cam["reason"]


def test_a_viewer_screenshot_that_misses_says_by_how_much(tmp_path):
    pic = screenshot(tmp_path, cam=PerspectiveCamera.look_at((14.0, -22.0, 9.0), (4.0, 0.0, 6.0), 45.0, W, H))
    src = add_source(tmp_path, pic, kind="viewer_screenshot", title="Grab", now=NOW, viewer_camera=CAM.to_contract())
    fit_viewer(tmp_path, src["id"], scene(), now=NOW)
    cam = table(tmp_path, "cameras.json")["cameras"][-1]
    assert cam["gate"] == "failed"
    assert "under the 80% gate" in cam["reason"], cam["reason"]


def test_points_no_camera_can_come_from_are_refused_naming_the_picture_and_nothing_is_recorded(tmp_path, capsys,
                                                                                               monkeypatch):
    # five points on one line of the model (the column's edge): before, OpenCV's assertion escaped as cv2.error
    pic = screenshot(tmp_path)
    src = add_source(tmp_path, pic, kind="photo", title="Photo", now=NOW)
    line = [[-0.5, -0.5, z] for z in (0.0, 2.5, 5.0, 7.5, 10.0)]
    pts = [{"px": CAM.project([w])[0].tolist(), "world": w} for w in line]
    with pytest.raises(IntakeError, match=rf"{src['id']}: no camera from its 5 control points: .*one straight line"):
        fit_points(tmp_path, src["id"], pts, now=NOW)
    assert not (tmp_path / "survey" / "cameras.json").exists()
    # and the command says so as its error, exit 2, not a traceback
    (tmp_path / "pts.json").write_text(json.dumps(pts), encoding="utf-8")
    (tmp_path / "output.ifc").write_text("ISO-10303-21;\n", encoding="utf-8")
    monkeypatch.setattr(Scene, "from_ifc", classmethod(lambda cls, *a, **k: scene()))
    code = main(["add", "--workdir", str(tmp_path), "--picture", str(pic), "--kind", "photo", "--title", "Photo",
                 "--points", "pts.json"])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 2 and "one straight line" in out["error"]


def test_a_subset_the_check_cannot_fit_is_named_in_the_log_not_skipped_silently(tmp_path, caplog):
    from tools.survey.intake import check_points

    # four corners on the column's edge and one off it: without the fifth, the rest are one line and give no camera
    world = [[-0.5, -0.5, z] for z in (0.0, 2.5, 5.0, 7.5)] + [[6.0, 0.5, 11.0]]
    pts = [{"px": CAM.project([w])[0].tolist(), "world": w} for w in world]
    with caplog.at_level("WARNING", logger="tools.survey.intake"):
        check_points(pts, W, H)
    assert "without point 5" in caplog.text and "one straight line" in caplog.text


# --- survey 1.8: a camera with no control points, through the same gate -------------------------------------


def _datum_answer(tmp: Path, camd: dict, qid: str = "q-align-site", at: str = "2026-12-06T10:00:00Z") -> None:
    """What Datum writes when the person presses Use this camera (survey-question 1.6)."""
    q = {"version": "1.6", "id": qid, "kind": "align", "blocking": False, "askedAt": NOW, "source": "site", "points": 4,
         "question": "Line it up?", "status": "answered",
         "answer": {"words": "the beam  on the beam", "camera": camd, "cameraFrom": "datum", "at": at}}
    d = tmp / "survey" / "questions"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{qid}.json").write_text(json.dumps(q), encoding="utf-8")


def test_the_camera_the_person_set_in_datum_is_frozen_through_the_gate_once(tmp_path):
    from tools.survey.intake import answer_camera

    add_source(tmp_path, screenshot(tmp_path), kind="photo", title="Site", now=NOW, source_id="site")
    _datum_answer(tmp_path, CAM.to_contract())
    r = answer_camera(tmp_path, "q-align-site", scene(), now=NOW)
    assert r["fit"] == "passed" and r["cameraVersion"] == 1 and r["question"] == "q-align-site"
    cam = table(tmp_path, "cameras.json")["cameras"][0]
    assert cam["method"] == "person" and cam["gate"] == "passed" and cam["residualMm"] == 0.0
    assert cam["camera"] == CAM.to_contract() and cam["agreement"]["outlineWithinPx"] >= 0.85
    assert '"the beam on the beam"' in cam["reason"] and cam["reason"].endswith("(q-align-site, datum 2026-12-06T10:00:00Z)")
    again = answer_camera(tmp_path, "q-align-site", scene(), now=NOW)
    assert again["cameraVersion"] == 1 and len(table(tmp_path, "cameras.json")["cameras"]) == 1  # once per answer


def test_a_datum_camera_that_misses_is_kept_failed_and_the_person_is_asked_again_with_the_reason(tmp_path):
    from tools.survey.intake import answer_camera

    add_source(tmp_path, screenshot(tmp_path), kind="photo", title="Site", now=NOW, source_id="site")
    off = PerspectiveCamera.look_at((14.0, -22.0, 9.0), (5.0, 0.0, 6.0), 45.0, W, H)  # turned away from the photo's
    _datum_answer(tmp_path, off.to_contract())
    r = answer_camera(tmp_path, "q-align-site", scene(), now=NOW)
    assert r["fit"] == "failed"
    cam = table(tmp_path, "cameras.json")["cameras"][0]
    assert cam["gate"] == "failed" and cam["method"] == "person" and "gate" in cam["reason"]
    q = json.loads((tmp_path / "survey/questions/q-align-site.json").read_text(encoding="utf-8"))
    assert q.get("status", "open") == "open" and "answer" not in q  # asked again
    assert "does not line the model up" in q["question"] and "gate" in q["question"]


def test_an_answer_without_a_datum_camera_is_refused_by_name(tmp_path):
    from tools.survey.intake import answer_camera

    add_source(tmp_path, screenshot(tmp_path), kind="photo", title="Site", now=NOW, source_id="site")
    _datum_answer(tmp_path, CAM.to_contract())
    q = tmp_path / "survey/questions/q-align-site.json"
    doc = json.loads(q.read_text(encoding="utf-8"))
    doc["answer"].pop("cameraFrom")
    q.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(IntakeError, match="no camera set in Datum"):
        answer_camera(tmp_path, "q-align-site", scene(), now=NOW)
    smaller = CAM.to_contract() | {"imageW": W // 2}
    _datum_answer(tmp_path, smaller)
    with pytest.raises(IntakeError, match="the picture 320x240"):
        answer_camera(tmp_path, "q-align-site", scene(), now=NOW)
    assert not (tmp_path / "survey/cameras.json").exists() or not table(tmp_path, "cameras.json")["cameras"]


def test_a_pose_heimdals_script_solved_is_frozen_as_registration_only_through_the_gate(tmp_path, monkeypatch, capsys):
    import tools.survey.__main__ as cli

    add_source(tmp_path, screenshot(tmp_path), kind="photo", title="Site", now=NOW, source_id="site")
    import contextlib

    monkeypatch.setattr(cli, "_eyes", lambda args, model=None: contextlib.nullcontext(scene()))
    scripts = tmp_path / "survey" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "solved.json").write_text(json.dumps(CAM.to_contract()), encoding="utf-8")
    seed = PerspectiveCamera.look_at((15.0, -21.0, 8.0), (0.0, 0.0, 6.0), 48.0, W, H)
    (scripts / "seed.json").write_text(json.dumps(seed.to_contract()), encoding="utf-8")
    argv = ["camera", "--workdir", str(tmp_path), "--source", "site", "--camera", "survey/scripts/solved.json",
            "--seed", "survey/scripts/seed.json", "--model-version", "3", "--reason", "outline refined from the seed"]
    assert main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["fit"] == "passed" and out["cameraVersion"] == 1
    cam = table(tmp_path, "cameras.json")["cameras"][0]
    assert cam["method"] == "registration" and cam["modelVersion"] == 3 and cam["seed"] == seed.to_contract()
    (scripts / "solved.json").write_text(json.dumps(seed.to_contract()), encoding="utf-8")  # the seed itself misses
    assert main(argv) == 1
    assert table(tmp_path, "cameras.json")["cameras"][1]["gate"] == "failed"
    assert main(argv[:5] + ["--camera", "survey/scripts/solved.json", "--seed", "../../outside.json",
                            "--model-version", "3", "--reason", "x"]) == 2  # nothing outside the workdir


def test_a_path_written_from_the_folder_the_command_runs_in_is_read_once_not_joined_twice(tmp_path, monkeypatch):
    from tools.survey.__main__ import given

    wd = tmp_path / "handoff" / "L1"
    (wd / "photos").mkdir(parents=True)
    photo = wd / "photos" / "p.png"
    photo.write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    assert given(wd, "handoff/L1/photos/p.png") == photo.resolve()  # not handoff/L1/handoff/L1/photos/p.png
    assert given(wd, "photos/p.png") == photo.resolve()  # under the working directory, as before
    with pytest.raises(IntakeError):
        given(wd, "../elsewhere.png")
    (tmp_path / "outside.png").write_bytes(b"x")
    assert given(wd, "outside.png") == (wd / "outside.png").resolve()  # never the one outside it


@pytest.mark.parametrize("live_flag", [False, True])
def test_the_fixed_commands_probe_the_datum_port_only_when_asked(tmp_path, monkeypatch, live_flag):
    from tools.survey import live

    calls = []
    monkeypatch.setattr(live, "start", lambda *a, **k: calls.append(a) or None)
    argv = ["add", "--workdir", str(tmp_path), "--picture", "missing.png", "--kind", "photo", "--title", "t"]
    assert main(argv + (["--live"] if live_flag else [])) == 2  # no picture: refused after the start
    assert len(calls) == (1 if live_flag else 0)
