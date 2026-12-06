"""The survey's drones in the person's open Datum: where the survey is looking, live.

    from tools.survey import live
    view = live.start()        # None when no Datum app is open (or LITE_STEP_LIVE_VIEW=0)
    ...                        # every sensor.look / look_many is shown while it runs
    live.stop(view)

When the desktop app is open on port 8765 (`lite-step datum open`, the shortcut; $LITE_STEP_LIVE_PORT moves it),
each picture being worked on gets one drone (native-control robots, 0.21) labelled with its source id, and the
drone follows the cameras sensed for that picture (a fit, a candidate pose, a face rotation, each step of a
silhouette refinement, a round's shots): at most every `STEP_S` it flies to the newest one, so a fast search is
sampled, not replayed. Its trail (the last 30 s) draws the search. The drones are
left where the survey last looked, so the person sees which camera each picture ended on; loading another model
removes them.

Only for showing. Measuring never reads the person's window (`sensor.look` senses through its own engine or the ray caster),
the drones are never arbitrated and never in a capture, and a refusal (a drone that would stand inside the model
or on another drone) skips that one move. Only the newest camera per picture waits to be sent, so a search of
thousands of cameras costs it nothing. With no app open, or no Datum client to talk to
it, `start` logs why and returns None: the survey runs the same without it. Agents in a sandbox cannot reach a
local port; they get None.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import socket
import threading
from typing import Any, Sequence

from . import sensor
from .camera import PerspectiveCamera

logger = logging.getLogger(__name__)

PORT = 8765  # tools/datum/cli.py DEFAULT_PORT: the Datum `lite-step datum open` and VS Code use
STEP_S = 0.1
MAX_DRONES = 24  # the engine holds 100 robots; a survey never needs more than a picture each
_ID = re.compile(r"[^a-z0-9_-]+")


def _listening(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def robot_id(label: str) -> str:
    """`survey-<label>` as a robot id (`[a-z0-9][a-z0-9_-]{0,31}`). A label that had to be changed (cut, lowered,
    cleaned) gets a short hash of the whole label, so two labels never share a drone."""
    slug = _ID.sub("-", label.lower()).strip("-") or "survey"
    rid = f"survey-{slug}"
    if slug == label and len(rid) <= 32:
        return rid
    tag = hashlib.sha256(label.encode("utf-8")).hexdigest()[:6]
    return f"{rid[:25].rstrip('-')}-{tag}"


def pose_of(cam: PerspectiveCamera) -> dict[str, list[float]]:
    return {"position": [float(v) for v in cam.position], "direction": [float(v) for v in cam.direction],
            "up": [float(v) for v in cam.up]}


class LiveView:
    """One connection to the person's Datum and a drone per label. Callable as a `sensor.watch` watcher."""

    def __init__(self, client: Any, error_type: type[Exception]):
        self._c = client
        self._error = error_type
        self._latest: dict[str, PerspectiveCamera] = {}
        self._spawned: set[str] = set()
        self._admitted: set[str] = set()  # the labels given a drone; only a new label counts against MAX_DRONES
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self.moves = 0
        self.skipped = 0
        self._thread = threading.Thread(target=self._run, name="survey-live-view", daemon=True)
        self._thread.start()

    def __call__(self, label: str, cams: Sequence[Any]) -> None:
        last = next((c for c in reversed(cams) if isinstance(c, PerspectiveCamera)), None)
        if last is None:  # an orthographic camera has no place to stand
            return
        with self._lock:
            if label not in self._admitted:
                if len(self._admitted) >= MAX_DRONES:
                    return
                self._admitted.add(label)
            self._latest[label] = last
        self._wake.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(1.0)
            self._wake.clear()
            self._send()
            self._stop.wait(STEP_S)
        self._send()  # where each picture ended

    def _send(self) -> None:
        with self._lock:
            todo, self._latest = self._latest, {}
        for label, cam in todo.items():
            rid = robot_id(label)
            try:
                self._place(rid, label, cam)
                self.moves += 1
            except self._error as exc:  # blocked (inside the model, on another drone): skip this move
                self.skipped += 1
                logger.debug("[survey.live] %s not moved: %s", rid, exc)
            except OSError as exc:  # the app closed: stop showing, the survey goes on
                logger.warning("[survey.live] the Datum app went away (%s); not shown any more", exc)
                self._stop.set()
                return

    def _place(self, rid: str, label: str, cam: PerspectiveCamera) -> None:
        if rid in self._spawned:
            self._c.call("robot.set", id=rid, pose=pose_of(cam))
            return
        try:
            self._c.call("robot.spawn", id=rid, kind="drone", pose=pose_of(cam), label=label, fov=float(cam.fov_v_deg))
        except self._error as exc:
            if getattr(exc, "code", "") != "invalid_args" or "args.id" not in str(exc):
                raise
            self._c.call("robot.set", id=rid, pose=pose_of(cam))  # left by an earlier run
        self._spawned.add(rid)

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        self._thread.join(10)
        try:
            self._c.close()
        except OSError:
            pass
        logger.info("[survey.live] %d drone(s) shown, %d move(s), %d skipped", len(self._spawned), self.moves,
                    self.skipped)


def start(port: int | None = None) -> LiveView | None:
    """Show the survey's sensing in the open Datum app, or None (and why, in the log)."""
    if os.environ.get("LITE_STEP_LIVE_VIEW", "1") == "0":
        return None
    port = port or int(os.environ.get("LITE_STEP_LIVE_PORT", PORT))
    if not _listening(port):
        logger.info("[survey.live] no Datum app on port %d: the survey's drones are not shown", port)
        return None
    from .sensor import _import_datum_client, datum_choice  # noqa: PLC0415

    choice = datum_choice()
    if choice is None:
        logger.info("[survey.live] a Datum app listens on %d but no Datum source is chosen to talk to it "
                    "(`lite-step datum setup`); not shown", port)
        return None
    try:
        gn, _launch = _import_datum_client(choice[0])
        client = gn.client.connect(port, source="script", client_name="lite-step-survey", timeout=10)
    except Exception as exc:  # noqa: BLE001 - showing is optional; the reason is said
        logger.warning("[survey.live] could not connect to the Datum app on %d: %s; not shown", port, exc)
        return None
    view = LiveView(client, gn.client.CommandError)
    sensor.watch(view)
    logger.info("[survey.live] the survey's drones are shown in the Datum app on port %d", port)
    return view


def stop(view: LiveView | None) -> None:
    if view is None:
        return
    sensor.unwatch(view)
    view.stop()


__all__ = ["LiveView", "pose_of", "robot_id", "start", "stop"]
