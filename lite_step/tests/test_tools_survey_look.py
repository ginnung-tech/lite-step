"""The one way the survey sees the model (`look`, tools/survey/sensor.py) and its live view in a Datum app (live.py).

The gates, fits and searches take a `Scene` or a sensor and render through `look`; a watcher (the live view)
hears every camera sensed. The live view is tested against a fake Datum client: the real app is the person's."""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
cv2 = pytest.importorskip("cv2")

from tools.survey import live, sensor  # noqa: E402
from tools.survey.camera import OrthoCamera, PerspectiveCamera  # noqa: E402
from tools.survey.raycast import Raycaster  # noqa: E402
from tools.survey.intake import add_source, gate_camera  # noqa: E402
from tools.survey.scene import Scene  # noqa: E402
from tools.survey.sensor import RaycastSensor  # noqa: E402


def _box(x0, y0, z0, x1, y1, z1):
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return v, np.array(f)


def _scene() -> Scene:
    return Scene.from_meshes([("A", "wall", "IfcWall", *_box(0, 0, 0, 4, 0.3, 3)),
                              ("B", "column", "IfcColumn", *_box(1, -2, 0, 1.4, -1.6, 3))])


class CountingSensor:
    """A sensor that is not a Scene: what a Datum sensor looks like to the survey, drawn by the ray caster."""
    backend = "counting"

    def __init__(self, scene: Scene):
        self.scene, self._d, self.cams = scene, Raycaster(scene), []

    def render(self, cam):
        return self.render_many([cam])[0]

    def render_many(self, cams):
        self.cams += list(cams)
        return [self._d.render(c) for c in cams]

    def close(self):
        pass


CAM = PerspectiveCamera.look_at((6, -7, 4), (2, 0, 1), 50.0, 160, 100)


def test_a_scene_and_a_sensor_see_the_same_and_the_scene_is_wrapped_once():
    scene = _scene()
    a = sensor.look(scene, CAM)
    b = sensor.look(CountingSensor(scene), CAM)
    assert np.array_equal(a.element, b.element)
    assert np.allclose(a.depth, b.depth)
    assert sensor.as_sensor(scene) is sensor.as_sensor(scene)
    assert isinstance(sensor.as_sensor(scene), RaycastSensor)
    lo, hi = sensor.bounds(scene)
    assert lo == pytest.approx([0, -2, 0])
    assert hi == pytest.approx([4, 0.3, 3])
    assert sensor.bounds(CountingSensor(scene))[1] == pytest.approx([4, 0.3, 3])  # through the sensor's own table


def test_watchers_hear_every_camera_and_one_that_fails_stops_nothing(caplog):
    heard: list[tuple[str, int]] = []

    def good(label, cams):
        heard.append((label, len(cams)))

    def bad(label, cams):
        raise RuntimeError("the app went away")

    sensor.watch(bad)
    sensor.watch(good)
    try:
        frames = sensor.look_many(_scene(), [CAM, CAM], label="ext-01")
    finally:
        sensor.unwatch(bad)
        sensor.unwatch(good)
    assert len(frames) == 2
    assert heard == [("ext-01", 2)]
    assert "a watcher failed" in caplog.text
    sensor.look(_scene(), CAM)
    assert heard == [("ext-01", 2)], "an unwatched watcher hears nothing more"


def test_the_gate_senses_through_whatever_sensor_it_is_given(tmp_path):
    scene = _scene()
    s = CountingSensor(scene)
    pic = (Raycaster(scene).render(CAM).hit[..., None] * np.array([200, 200, 200]) + 30).astype(np.uint8)
    path = tmp_path / "in" / "shot.png"
    path.parent.mkdir()
    cv2.imwrite(str(path), pic)
    add_source(tmp_path, path, kind="screenshot", title="Shot", now="2026-12-06T12:00:00Z", source_id="shot")
    entry = gate_camera(tmp_path, "shot", CAM.to_contract(), s, method="person", now="2026-12-06T12:00:00Z",
                        reason="test")
    assert entry["gate"] == "passed", entry["reason"]
    assert len(s.cams) == 1, "the gate rendered through the sensor, not a ray caster of its own"


class FakeError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


class FakeDatum:
    """robot.spawn / robot.set as the engine answers them: a pose on another drone is refused (blocked)."""

    def __init__(self, existing=()):
        self.calls: list[tuple[str, dict]] = []
        self.robots = set(existing)
        self.blocked_at: list[float] = []
        self.done = threading.Event()
        self.spawned = threading.Event()

    def call(self, cmd, **args):
        self.calls.append((cmd, args))
        if any(abs(args["pose"]["position"][0] - x) < 1e-9 for x in self.blocked_at):
            raise FakeError("blocked", "within 0.5 m of robot 'x'")
        if cmd == "robot.spawn":
            if args["id"] in self.robots:
                raise FakeError("invalid_args", "robot 'id' is in use (at args.id)")
            self.robots.add(args["id"])
            self.spawned.set()
        elif args["id"] not in self.robots:
            raise FakeError("not_found", "no robot (at args.id)")
        return {}

    def close(self):
        self.done.set()


def _cam_at(x: float) -> PerspectiveCamera:
    return PerspectiveCamera.look_at((x, -20, 5), (0, 0, 2), 40.0, 64, 48)


def test_the_live_view_flies_one_drone_per_picture_to_the_last_camera():
    d = FakeDatum(existing={"survey-ext-11"})
    d.blocked_at = [99.0]
    view = live.LiveView(d, FakeError)
    view("ext-01", [_cam_at(1), _cam_at(2), _cam_at(3)])   # the newest camera is the one shown
    assert d.spawned.wait(5), "the worker sent the first camera"
    view("ext-11", [_cam_at(4)])                           # left by an earlier run: moved, not spawned again
    view("section-aa", [OrthoCamera((1, 0, 0), (0, 0, 1), 8.0, 1.0, 10.0, 10.0, 20, 20)])  # no place to stand
    view("ext-01", [_cam_at(99.0)])                        # refused by the engine: skipped, not fatal
    view.stop()
    assert d.done.is_set()
    by_id: dict[str, list] = {}
    for cmd, a in d.calls:
        by_id.setdefault(a["id"], []).append((cmd, a["pose"]["position"][0]))
    assert set(by_id) == {"survey-ext-01", "survey-ext-11"}
    assert by_id["survey-ext-01"][0][0] == "robot.spawn"
    assert all(x == 3 for c, x in by_id["survey-ext-01"] if c == "robot.spawn"), "only the newest camera is sent"
    assert by_id["survey-ext-11"][-1] == ("robot.set", 4)
    spawn = next(a for c, a in d.calls if c == "robot.spawn" and a["id"] == "survey-ext-01")
    assert spawn["label"] == "ext-01"
    assert spawn["kind"] == "drone"
    assert spawn["fov"] == pytest.approx(40.0)
    assert view.skipped >= 1


def test_no_app_or_switched_off_means_no_live_view(monkeypatch):
    monkeypatch.setenv("LITE_STEP_LIVE_VIEW", "0")
    assert live.start() is None
    monkeypatch.setenv("LITE_STEP_LIVE_VIEW", "1")
    monkeypatch.setattr(live, "_listening", lambda port: False)
    assert live.start(port=1) is None


def test_robot_ids_are_what_the_engine_takes():
    import re

    for label in ("ext-01", "Ext 01 (front)", "round-12", "x" * 80, "ÆØÅ"):
        rid = live.robot_id(label)
        assert re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,31}", rid), rid
    assert json.dumps(live.pose_of(_cam_at(1)))


def test_two_long_labels_never_share_a_drone_and_short_ones_read_as_given():
    a, b = "abcdefghijklmnopqrstuvwxy-a", "abcdefghijklmnopqrstuvwxy-b"
    assert live.robot_id(a) != live.robot_id(b)
    assert live.robot_id("Ext 01") != live.robot_id("ext-01"), "a cleaned label is not taken for another"
    assert live.robot_id("ext-01") == "survey-ext-01"


def test_at_the_drone_limit_the_pictures_already_shown_still_move(monkeypatch):
    import time

    monkeypatch.setattr(live, "MAX_DRONES", 2)
    d = FakeDatum()
    view = live.LiveView(d, FakeError)
    view("a", [_cam_at(1)])
    view("b", [_cam_at(2)])
    deadline = time.monotonic() + 5
    while len(d.robots) < 2 and time.monotonic() < deadline:  # both sent: nothing is pending any more
        time.sleep(0.01)
    view("c", [_cam_at(3)])                                # a third picture: over the limit, not shown
    view("a", [_cam_at(5)])                                # a picture already shown still moves
    view.stop()
    assert {a["id"] for _, a in d.calls} == {"survey-a", "survey-b"}
    assert ("robot.set", 5) in [(c, a["pose"]["position"][0]) for c, a in d.calls]


def test_a_missing_datum_is_a_cli_error_not_a_traceback(tmp_path, monkeypatch, capsys):
    from tools.survey import __main__ as cli

    (tmp_path / "output.ifc").write_text("ISO-10303-21;", encoding="utf-8")
    (tmp_path / "cam.json").write_text("{}", encoding="utf-8")

    def refuse(*a, **kw):
        raise sensor.SensorError("no Datum source is chosen")
    monkeypatch.setattr(sensor, "open_sensor", refuse)
    rc = cli.main(["camera", "--workdir", str(tmp_path), "--source", "ext-01", "--camera", "cam.json", "--seed", "cam.json",
                   "--reason", "test", "--model-version", "1", "--sensor", "datum"])
    assert rc == 2
    assert "no Datum source is chosen" in json.loads(capsys.readouterr().out.strip().splitlines()[-1])["error"]
