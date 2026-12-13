"""``lite-step datum`` / ``lite-step render``: finding Datum, keeping the choice, and refusing loudly.

The render itself needs a Datum source and Godot; it runs only when ``LITE_STEP_TEST_DATUM`` names a
source and ``GODOT_BIN`` its Godot build (``test_render_six_views_with_a_datum_source``).
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tools.datum import cli, locate, stdio_engine  # noqa: E402
from tools.datum.locate import Asset, Datum, DatumError, Release  # noqa: E402

# Read before the fixture clears GODOT_BIN for the other tests.
REAL_DATUM, REAL_GODOT = os.environ.get("LITE_STEP_TEST_DATUM"), os.environ.get("GODOT_BIN")


@pytest.fixture(autouse=True)
def ginnung_home(tmp_path, monkeypatch):
    monkeypatch.setenv("GINNUNG_CONFIG_DIR", str(tmp_path / "home"))
    monkeypatch.delenv("GODOT_BIN", raising=False)
    monkeypatch.setattr(locate, "install_candidates", lambda os_name=None: [])
    monkeypatch.setattr(locate, "source_guesses", lambda start: [])  # a real clone beside this checkout
    return tmp_path / "home"


def fake_source(root: Path, protocol: str = "0.27") -> Path:
    for m in locate.SOURCE_MARKERS:
        (root / m).parent.mkdir(parents=True, exist_ok=True)
        (root / m).write_text("", encoding="utf-8")
    (root / "tools" / "ginnung_native" / "client.py").write_text(f'PROTOCOL = "{protocol}"  # the contract\n',
                                                                 encoding="utf-8")
    return root


def fake_godot(root: Path) -> Path:
    g = root / "godot.exe"
    g.write_text("", encoding="utf-8")
    return g


def run(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


def answers(*replies: str):
    it = iter(replies)
    asked: list[str] = []

    def ask(prompt: str) -> str:
        asked.append(prompt)
        return next(it)
    return ask, asked


def no_release(_url: str) -> bytes:
    raise urllib.error.HTTPError(_url, 404, "Not Found", {}, None)


# ── the kept choice ──────────────────────────────────────────────────────────


def test_a_kept_choice_reads_back_and_a_wrong_one_is_named(ginnung_home, tmp_path):
    d = Datum(kind="source", path=tmp_path / "src", godot=tmp_path / "g.exe")
    locate.write_config(d)
    assert locate.read_config() == d
    assert locate.read_config(tmp_path / "missing.json") is None
    for bad in ({"kind": "cloud", "path": "x"}, {"kind": "source"}, {"kind": "app", "path": "x", "godot": "g"},
                {"kind": "none", "path": "x"}, {"kind": "source", "path": "x", "extra": 1}, ["source"]):
        locate.config_path().write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(DatumError, match="datum.json"):
            locate.read_config()


# ── setup, in its order ──────────────────────────────────────────────────────


def test_setup_takes_a_local_source_and_its_godot(tmp_path):
    src, godot = fake_source(tmp_path / "datum-source"), fake_godot(tmp_path)
    ask, asked = answers(str(src), str(godot))
    chosen = cli.setup(ask, out=lambda *_: None, fetch=no_release)
    assert chosen == Datum(kind="source", path=src.resolve(), godot=godot.resolve())
    assert locate.read_config() == chosen
    assert "datum-source" in asked[0]  # the question names where the source comes from


def test_setup_offers_an_installed_datum_first(ginnung_home, tmp_path):
    downloaded = locate.downloads_dir() / "headless" / "v0.1.0"
    downloaded.mkdir(parents=True)
    ask, asked = answers("")  # Enter = yes
    chosen = cli.setup(ask, out=lambda *_: None, fetch=no_release)
    assert chosen == Datum(kind="headless", path=downloaded)
    assert len(asked) == 1


def test_no_datum_is_a_choice_that_is_kept_and_names_what_does_not_work(tmp_path):
    lines: list[str] = []
    ask, asked = answers("", "")  # skip the source, skip the download
    chosen = cli.setup(ask, out=lines.append, fetch=no_release)
    assert chosen == Datum(kind="none")
    assert locate.read_config() == Datum(kind="none")
    assert any("render" in ln for ln in lines)
    assert len(asked) == 2
    code, _out, err = run(["render", str(_an_ifc(tmp_path))])
    assert code == cli.EXIT_UNAVAILABLE
    assert "no Datum was chosen" in err
    assert "vision validator" in err
    assert run(["setup", "--none"])[0] == cli.EXIT_OK


def test_a_download_with_no_release_yet_says_so(tmp_path):
    lines: list[str] = []
    ask, _ = answers("", "h")
    cli.setup(ask, out=lines.append, fetch=no_release)
    assert any("no published release yet" in ln for ln in lines)


def test_a_source_beside_the_checkout_is_offered_and_can_be_skipped(tmp_path, monkeypatch):
    src, godot = fake_source(tmp_path / "datum-source"), fake_godot(tmp_path)
    monkeypatch.setattr(locate, "source_guesses", lambda start: [src])
    ask, asked = answers("", str(godot))  # Enter takes the source found beside the checkout
    assert cli.setup(ask, out=lambda *_: None, fetch=no_release).path == src
    ask, asked = answers("n", "")  # n skips it, Enter declines the download
    assert cli.setup(ask, out=lambda *_: None, fetch=no_release) == Datum(kind="none")
    assert str(src) in asked[0]


def test_a_folder_that_is_not_a_datum_source_is_refused_by_name(tmp_path):
    (tmp_path / "x").mkdir()
    code, _out, err = run(["setup", "--source", str(tmp_path / "x"), "--godot", str(fake_godot(tmp_path))])
    assert code == cli.EXIT_UNAVAILABLE
    assert "engine/project.godot" in err


# ── a release's file for this platform ───────────────────────────────────────


def test_the_release_file_is_picked_by_platform_and_flavour():
    names = ["datum-0.1.0-windows-x86_64.zip", "datum-headless-0.1.0-windows-x86_64.zip",
             "datum-0.1.0-macos-universal.dmg", "datum-headless-0.1.0-linux-x86_64.tar.gz",
             "datum-0.1.0-linux-x86_64.AppImage", "SHA512-SUMS.txt"]
    rel = Release(tag="v0.1.0", assets=tuple(Asset(n, f"https://x/{n}", 1, None) for n in names))
    assert locate.pick_asset(rel, "app", "windows").name == "datum-0.1.0-windows-x86_64.zip"
    assert locate.pick_asset(rel, "headless", "windows").name == "datum-headless-0.1.0-windows-x86_64.zip"
    assert locate.pick_asset(rel, "app", "macos").name == "datum-0.1.0-macos-universal.dmg"
    assert locate.pick_asset(rel, "headless", "linux").name == "datum-headless-0.1.0-linux-x86_64.tar.gz"
    assert locate.pick_asset(rel, "headless", "macos") is None  # "darwin" never matches "win"


def test_a_downloaded_file_with_the_wrong_hash_is_not_kept():
    rel = Release(tag="v1", assets=())
    asset = Asset("datum-headless-linux.tar.gz", "https://x/a", 3, "0" * 64)
    with pytest.raises(DatumError, match="sha256"):
        locate.download(asset, rel, "headless", fetch=lambda _u: b"abc")
    assert not any((locate.downloads_dir() / "headless" / "v1").iterdir())


# ── render refuses before it starts anything ─────────────────────────────────


def _an_ifc(tmp_path: Path) -> Path:
    ifc = tmp_path / "m.ifc"
    ifc.write_text("ISO-10303-21;\n", encoding="utf-8")
    return ifc


def test_render_with_no_choice_and_no_terminal_says_how_to_choose(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    code, _out, err = run(["render", str(_an_ifc(tmp_path))])
    assert code == cli.EXIT_UNAVAILABLE
    assert "lite-step datum setup" in err


def test_render_through_the_lite_step_command(tmp_path):
    locate.write_config(Datum(kind="none"))
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    p = subprocess.run([sys.executable, "-m", "lite_step", "render", str(_an_ifc(tmp_path))],
                       capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL)
    assert p.returncode == cli.EXIT_UNAVAILABLE, p.stderr
    assert "no Datum was chosen" in p.stderr


# ── open: show it to the person ──────────────────────────────────────────────


def test_open_finds_the_project_around_a_folder(tmp_path):
    proj = tmp_path / "P0001"
    (proj / "model").mkdir(parents=True)
    (proj / "model" / "output.py").write_text("", encoding="utf-8")
    (proj / "model" / "evidence").mkdir()
    assert cli.project_root(proj / "model" / "evidence") == proj
    assert cli.project_root(tmp_path) is None


def test_open_finds_a_project_in_the_project_layout(tmp_path):
    """lite-step#200: a deck tools/duck writes (project/scene.json, project/models/<id>/output.py) is a project."""
    proj = tmp_path / "P9002"
    (proj / "project" / "models" / "main").mkdir(parents=True)
    (proj / "project" / "scene.json").write_text("{}", encoding="utf-8")
    (proj / "project" / "models" / "main" / "output.py").write_text("", encoding="utf-8")
    (proj / "project" / "views").mkdir()
    assert cli.project_root(proj / "project" / "views") == proj
    assert cli.project_root(proj / "project" / "models" / "main") == proj
    assert cli.project_root(tmp_path) is None
    old = "project.open refused: not_found: no model/output.py in the working tree"
    d = Datum(kind="source", path=tmp_path / "datum")
    assert "older" in cli.stale_layout_hint(["open", str(proj)], old, d)
    assert cli.stale_layout_hint(["open", str(tmp_path)], old, d) is None, "a layout-1 clone has no such hint"
    assert cli.stale_layout_hint(["open", str(proj)], "build_failed", d) is None


def test_open_refuses_without_a_datum_and_with_nothing_to_show(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    locate.write_config(Datum(kind="none"))
    code, _out, err = run(["open", str(tmp_path)])
    assert code == cli.EXIT_UNAVAILABLE
    assert "no Datum was chosen" in err
    locate.write_config(Datum(kind="source", path=fake_source(tmp_path / "src"), godot=fake_godot(tmp_path)))
    started: list[list[str]] = []
    monkeypatch.setattr(cli, "datum_cli", lambda d, args, timeout=None: started.append(args))
    code, _out, err = run(["open", str(tmp_path / "empty")])
    assert code == cli.EXIT_UNAVAILABLE
    assert "model/output.py" in err
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    code, _out, err = run(["open", str(tmp_path / "notes.txt")])
    assert code == cli.EXIT_UNAVAILABLE
    assert ".py model or a .ifc" in err
    assert started == []  # nothing was started for a refusal


def test_open_sends_the_project_then_the_scene_and_the_result(tmp_path, monkeypatch):
    proj = tmp_path / "P0001"
    (proj / "model").mkdir(parents=True)
    (proj / "model" / "output.py").write_text("", encoding="utf-8")
    locate.write_config(Datum(kind="source", path=fake_source(tmp_path / "src"), godot=fake_godot(tmp_path)))
    sent: list[list[str]] = []

    class Done:
        returncode, stdout, stderr = 0, "", ""

    monkeypatch.setattr(cli, "listening", lambda port: True)  # a Datum is already running: none is started
    monkeypatch.setattr(cli, "datum_cli", lambda d, args, timeout=None: sent.append(args) or Done())
    code, out, _err = run(["open", str(proj), "--evidence", "bay-2", "--play", "egress-01"])
    assert code == cli.EXIT_OK, out
    assert sent == [["open", str(proj), "--port", "8765"], ["evidence", "open", "bay-2", "--port", "8765"],
                    ["sim", "play", "egress-01", "--port", "8765"]]


def test_open_lays_an_align_questions_picture_over_a_project_and_refuses_a_bare_model(tmp_path, monkeypatch):
    proj = tmp_path / "P0002"
    (proj / "model").mkdir(parents=True)
    (proj / "model" / "output.py").write_text("", encoding="utf-8")
    locate.write_config(Datum(kind="source", path=fake_source(tmp_path / "src"), godot=fake_godot(tmp_path)))
    sent: list[list[str]] = []

    class Done:
        returncode, stdout, stderr = 0, "", ""

    monkeypatch.setattr(cli, "listening", lambda port: True)
    monkeypatch.setattr(cli, "datum_cli", lambda d, args, timeout=None: sent.append(args) or Done())
    code, out, _err = run(["open", str(proj), "--align", "q-align-front"])
    assert code == cli.EXIT_OK, out
    assert sent == [["open", str(proj), "--port", "8765"], ["align", "open", "q-align-front", "--port", "8765"]]
    ifc = tmp_path / "m.ifc"
    ifc.write_text("ISO-10303-21;", encoding="utf-8")
    monkeypatch.setattr(cli, "bundle_for", lambda d, path: tmp_path / "m.glb")
    sent.clear()
    code, _out, err = run(["open", str(ifc), "--align", "q-align-front"])
    assert code == cli.EXIT_UNAVAILABLE and "needs a project" in err and sent == []


@pytest.mark.skipif(not (REAL_DATUM and REAL_GODOT),
                    reason="needs LITE_STEP_TEST_DATUM (a Datum source) and GODOT_BIN")
def test_render_six_views_with_a_datum_source(tmp_path):
    locate.write_config(Datum(kind="source", path=Path(REAL_DATUM), godot=Path(REAL_GODOT)))
    ifc = tmp_path / "chain.ifc"
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    subprocess.run([sys.executable, "-m", "lite_step", str(REPO / "examples" / "04_chain_with_windows.py"),
                    "-o", str(ifc)], check=True, env=env, capture_output=True)
    code, out, err = run(["render", str(ifc)])
    assert code == cli.EXIT_OK, err
    for side in cli.SIDES:
        png = tmp_path / f"render_{side}.png"
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert png.stat().st_size > 20_000
        assert f"render_{side}.png" in out
        listed = json.loads((tmp_path / f"render_{side}.elements.json").read_text(encoding="utf-8"))
        assert listed["picture"] == f"render_{side}.png"
        assert listed["elements"], f"{side}: nothing listed in view"
        distances = [e["distanceMm"] for e in listed["elements"]]
        assert distances == sorted(distances), f"{side}: not closest first"
        assert any(e["visibleShare"] for e in listed["elements"]), f"{side}: no pixel shares (no id pass?)"
        assert f"render_{side}.elements.json" in out


# ── an agent's Datum: a stale source is named, engines need no port ─────────


def test_status_names_a_source_too_old_to_drive_and_says_to_pull_it(tmp_path):
    old = Datum(kind="source", path=fake_source(tmp_path / "old", "0.25"), godot=fake_godot(tmp_path))
    problems = cli.usable(old)
    assert len(problems) == 1 and "0.25" in problems[0] and "0.26" in problems[0] and "pull" in problems[0]
    fresh = Datum(kind="source", path=fake_source(tmp_path / "new", "0.27"), godot=old.godot)
    assert cli.usable(fresh) == []
    # Not imported yet: a note for sandboxes, not a refusal (the first render imports it).
    assert any("not imported yet" in n for n in cli.notes(fresh))
    (fresh.path / "engine" / ".godot" / "imported").mkdir(parents=True)
    assert not any("not imported" in n for n in cli.notes(fresh))
    assert "0.27" in cli.notes(fresh)[0]


def test_a_source_without_a_readable_version_is_not_driven(tmp_path):
    src = fake_source(tmp_path / "src")
    (src / "tools" / "ginnung_native" / "client.py").write_text("PROTOCOL = 27\n", encoding="utf-8")
    assert locate.source_protocol(src) is None
    assert "unreadable" in cli.usable(Datum(kind="source", path=src, godot=fake_godot(tmp_path)))[0]


class _FakeGn:
    """Datum's client package as stdio_engine sees it: a protocol, a client module, a Client."""

    def __init__(self, protocol: str, client_cls):
        self.PROTOCOL = protocol
        self.Client = client_cls
        self.client = SimpleNamespace(_StdioTransport=lambda proc: SimpleNamespace(proc=proc), CLIENT_NAME="t")

    @staticmethod
    def parse_protocol(v: str) -> tuple[int, int]:
        major, minor = v.split(".")
        return int(major), int(minor)


def test_the_engine_is_started_over_stdio_and_a_refused_one_is_stopped(tmp_path, monkeypatch):
    started: list = []
    real_popen = subprocess.Popen

    def popen(argv, **kw):
        started.append(argv)
        # A stand-in engine: it waits for its standard input to close, as Datum's does.
        return real_popen([sys.executable, "-c", "import sys; sys.stdin.read()"], **kw)
    monkeypatch.setattr(stdio_engine.subprocess, "Popen", popen)
    launch = SimpleNamespace(ensure_imported=lambda: None, godot_bin=lambda: "godot", ENGINE_DIR=tmp_path / "engine",
                             RENDERERS={"forward_plus": []})

    def refuse(transport, *_a):
        refuse.proc = transport.proc
        raise ConnectionError("engine speaks 0.25")
    with pytest.raises(ConnectionError):
        stdio_engine.start(_FakeGn("0.27", refuse), launch, out_dir=tmp_path / "out", log_dir=tmp_path / "logs")
    assert refuse.proc.poll() is not None  # stopped by its own handle, not left running
    argv = started[0]
    assert argv[argv.index("--control") + 1] == "stdio" and not any(str(x).startswith("ws:") for x in argv)
    assert (tmp_path / "logs" / "engine-stderr.log").is_file()

    class Ok:
        def __init__(self, transport, *_a):
            self._t = transport

        def close(self):
            self._t.proc.stdin.close()
    client = stdio_engine.start(_FakeGn("0.27", Ok), launch, out_dir=tmp_path / "out", log_dir=tmp_path / "logs",
                                model=tmp_path / "m.glb")
    assert started[1][-2:] == ["--model", str(tmp_path / "m.glb")]
    stdio_engine.stop(client)
    assert client._t.proc.poll() == 0  # it quit because its standard input closed


def test_an_engine_whose_default_places_are_unwritable_gets_its_own(tmp_path, monkeypatch):
    # A sandbox that refuses the user's AppData: a file stands where the folders would be, so nothing under it
    # can be made. Without the move the builder failed with "exited 1 without a result".
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    home = tmp_path / "work" / "engine-home"
    for windows, user_var in ((True, "APPDATA"), (False, "XDG_DATA_HOME")):
        cache_var = "LOCALAPPDATA" if windows else "XDG_CACHE_HOME"
        env = stdio_engine.engine_env(home, {user_var: str(blocker / "a"), cache_var: str(blocker / "b"),
                                             "KEEP": "1"}, windows=windows)
        assert env is not None and env["KEEP"] == "1"
        assert env[user_var] == str(home / "data") and env["GINNUNG_NATIVE_CACHE"] == str(home / "cache")
    ok = {"APPDATA": str(tmp_path / "a"), "LOCALAPPDATA": str(tmp_path / "b")}
    assert stdio_engine.engine_env(home, ok, windows=True) is None  # writable: the engine keeps the user's own
    given = stdio_engine.engine_env(home, {**ok, "GINNUNG_NATIVE_CACHE": str(blocker / "c")}, windows=True)
    assert given["GINNUNG_NATIVE_CACHE"] == str(home / "cache") and given["APPDATA"] == ok["APPDATA"]

    seen: list = []
    real_popen = subprocess.Popen

    def popen(argv, **kw):
        seen.append(kw.get("env"))
        return real_popen([sys.executable, "-c", "import sys; sys.stdin.read()"], **{k: v for k, v in kw.items()
                                                                                    if k != "env"})
    monkeypatch.setattr(stdio_engine.subprocess, "Popen", popen)
    monkeypatch.setattr(stdio_engine.os, "environ", {"APPDATA": str(blocker / "a"), "LOCALAPPDATA": str(blocker / "b"),
                                                     "XDG_DATA_HOME": str(blocker / "a"),
                                                     "XDG_CACHE_HOME": str(blocker / "b")})
    launch = SimpleNamespace(ensure_imported=lambda: None, godot_bin=lambda: "godot", ENGINE_DIR=tmp_path / "engine",
                             RENDERERS={"forward_plus": []})

    class Ok:
        def __init__(self, transport, *_a):
            self._t = transport

        def close(self):
            self._t.proc.stdin.close()
    client = stdio_engine.start(_FakeGn("0.27", Ok), launch, out_dir=tmp_path / "out", log_dir=tmp_path / "logs")
    stdio_engine.stop(client)
    assert seen[0]["GINNUNG_NATIVE_CACHE"] == str(tmp_path / "logs" / "engine-home" / "cache")


def test_a_stale_source_is_named_before_an_engine_starts():
    assert stdio_engine.stale_source(_FakeGn("0.27", None), Path("x")) is None
    said = stdio_engine.stale_source(_FakeGn("0.25", None), Path("datum-src"))
    assert "0.25" in said and "0.26" in said and "git -C datum-src pull" in said


def test_slides_are_the_presentations_views_in_order(tmp_path):
    root = tmp_path / "deck"
    (root / "project" / "presentations").mkdir(parents=True)
    (root / "project" / "presentations" / "main.json").write_text(json.dumps(
        {"presentation": "1.0", "slides": [{"view": "photo-01"}, {"view": "overview"}]}), encoding="utf-8")
    assert cli.presentation_views(root, "main") == ["photo-01", "overview"]
    with pytest.raises(ValueError, match="no presentation 'other'"):
        cli.presentation_views(root, "other")


def test_factortest_renders_only_with_a_datum_that_has_stage_render(tmp_path):
    from tools.factortest import render as R
    src = fake_source(tmp_path / "datum")
    locate.write_config(Datum(kind="source", path=src, godot=fake_godot(tmp_path)))
    with pytest.raises(RuntimeError, match="has no stage.render"):
        R.datum()
    (src / "engine" / "control").mkdir(parents=True)
    (src / "engine" / "control" / "stage_render.gd").write_text("", encoding="utf-8")
    assert R.datum().path == src


# ── a shared Datum: connect only, and never a second one on a held port ─────────────────────────────

class _Reply:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def _project(tmp_path: Path, name: str = "P0001") -> Path:
    proj = tmp_path / name
    (proj / "project" / "presentations").mkdir(parents=True)
    (proj / "project" / "scene.json").write_text("{}", encoding="utf-8")
    (proj / "project" / "presentations" / "main.json").write_text(json.dumps(
        {"presentation": "1.0", "slides": [{"view": "overview"}]}), encoding="utf-8")
    locate.write_config(Datum(kind="source", path=fake_source(tmp_path / "src"), godot=fake_godot(tmp_path)))
    return proj


def _holder_file(home: Path, port: int, pid: int) -> Path:
    f = home / "datum" / f"control-{port}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"port": port, "secret": "not-read", "pid": pid}), encoding="utf-8")
    return f


def _no_datum(monkeypatch) -> list[list[str]]:
    """No Datum answers; what would be run in the Datum source is recorded instead."""
    sent: list[list[str]] = []
    monkeypatch.setattr(cli, "listening", lambda port: False)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    monkeypatch.setattr(cli, "datum_cli", lambda d, args, timeout=None: sent.append(args) or _Reply(1, "", "no"))
    return sent


def test_require_running_starts_nothing_and_says_so(tmp_path, monkeypatch):
    proj = _project(tmp_path)
    sent = _no_datum(monkeypatch)
    code, _out, err = run(["open", str(proj), "--require-running", "--port", "8799"])
    assert code == cli.EXIT_FAILED
    assert "No running Datum reachable on port 8799" in err and "none was started" in err
    code, _out, err = run(["slides", str(proj), "--out", str(tmp_path / "out"), "--shared", "--require-running"])
    assert code == cli.EXIT_FAILED and "No running Datum reachable on port 8765" in err
    assert sent == []  # no `run`, and nothing sent to a Datum that is not there
    # Without the flag the same call does start one: the flag is what held it back.
    code, _out, err = run(["open", str(proj), "--port", "8799"])
    assert sent == [["run", "--port", "8799", "--detach", "--json"]] and "Datum did not start" in err


def test_the_environment_asks_for_connect_only_too(tmp_path, monkeypatch):
    proj = _project(tmp_path)
    sent = _no_datum(monkeypatch)
    monkeypatch.setenv(cli.REQUIRE_RUNNING_ENV, "1")
    code, _out, err = run(["slides", str(proj), "--out", str(tmp_path / "out"), "--shared"])
    assert code == cli.EXIT_FAILED and "none was started" in err and cli.REQUIRE_RUNNING_ENV in err
    with pytest.raises(RuntimeError, match="No running Datum reachable on port 8765"):
        cli.ensure_running(locate.read_config(), cli.DEFAULT_PORT)  # the factor test harness's way in
    assert sent == []
    monkeypatch.setenv(cli.REQUIRE_RUNNING_ENV, "0")
    with pytest.raises(RuntimeError, match="Datum did not start"):
        cli.ensure_running(locate.read_config(), cli.DEFAULT_PORT, out=lambda s: None)
    assert sent == [["run", "--port", "8765", "--detach", "--json"]]


def test_no_second_datum_on_a_port_a_running_one_holds(tmp_path, monkeypatch, ginnung_home):
    proj = _project(tmp_path)
    sent = _no_datum(monkeypatch)
    f = _holder_file(ginnung_home, 8765, os.getpid())  # a process that runs: this one
    code, _out, err = run(["open", str(proj)])
    assert code == cli.EXIT_FAILED
    assert f"a Datum with pid {os.getpid()} holds that port" in err and "Nothing was started" in err
    assert "not-read" not in err  # the secret stays in its file
    assert sent == []
    # A file left by a Datum that is gone holds nothing: one is started.
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    _holder_file(ginnung_home, 8765, gone.pid)
    assert cli.port_holder(8765) is None
    run(["open", str(proj)])
    assert sent == [["run", "--port", "8765", "--detach", "--json"]]
    # A file that is not one is no holder either.
    f.write_text("{not json", encoding="utf-8")
    assert cli.port_holder(8765) is None
    f.write_text(json.dumps({"pid": True}), encoding="utf-8")
    assert cli.port_holder(8765) is None


def test_one_refused_connection_is_not_no_datum(tmp_path, monkeypatch):
    proj = _project(tmp_path)
    sent: list[list[str]] = []
    asked: list[int] = []
    monkeypatch.setattr(cli, "listening", lambda port: asked.append(port) is None and len(asked) >= 2)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    monkeypatch.setattr(cli, "datum_cli", lambda d, args, timeout=None: sent.append(args) or _Reply())
    code, out, _err = run(["open", str(proj), "--require-running"])
    assert code == cli.EXIT_OK, out
    assert len(asked) == 2 and sent == [["open", str(proj), "--port", "8765"]]


def test_slides_say_when_another_client_took_the_window(tmp_path, monkeypatch):
    proj = _project(tmp_path)
    shown = {"repo": str(proj)}

    def datum(d, args, timeout=None):
        if args[0] == "capture":
            folder = Path(args[args.index("--out") + 1])
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "rgb.png").write_bytes(b"png")
            return _Reply(0, json.dumps({"files": {"rgb": str(folder / "rgb.png")}}))
        if args[0] == "hello":
            return _Reply(0, json.dumps({"protocol": "0.49", "project": dict(shown)}))
        return _Reply(0, "{}")

    monkeypatch.setattr(cli, "listening", lambda port: True)
    monkeypatch.setattr(cli, "datum_cli", datum)
    code, out, err = run(["slides", str(proj), "--out", str(tmp_path / "out"), "--shared"])
    assert code == cli.EXIT_OK, err
    assert (tmp_path / "out" / "01-overview.png").is_file() and "1 slide(s)" in out
    shown["repo"] = str(tmp_path / "P0002")  # another client's project.open came in between
    code, _out, err = run(["slides", str(proj), "--out", str(tmp_path / "out"), "--shared"])
    assert code == cli.EXIT_FAILED
    assert "now shows" in err and "P0002" in err and "another client" in err


def test_slides_are_drawn_by_an_engine_of_their_own_unless_shared(tmp_path, monkeypatch):
    """The default asks nothing of the Datum on the port: no listening check, no `run`, no port in the call."""
    proj = _project(tmp_path)
    sent = _no_datum(monkeypatch)
    monkeypatch.setenv(cli.REQUIRE_RUNNING_ENV, "1")        # connect-only is about the shared Datum, not this
    ran = []

    def fake_run(argv, **kw):
        ran.append(argv)
        out = Path(argv[argv.index("--out") + 1])
        (out / "01-overview.png").write_bytes(b"png")
        return _Reply(0, json.dumps({"ok": True, "files": [str(out / "01-overview.png")], "project": {}}))

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    code, out, err = run(["slides", str(proj), "--out", str(tmp_path / "out")])
    assert code == cli.EXIT_OK, err
    assert sent == []
    assert len(ran) == 1
    argv = ran[0]
    assert Path(argv[1]).name == "slides_drive.py"
    assert "--port" not in argv
    assert argv[argv.index("--views") + 1:] == ["overview"]
    assert argv[argv.index("--project") + 1] == str(proj)
    assert "engine of this command's own" in out
    assert (tmp_path / "out" / "01-overview.png").is_file()

    monkeypatch.setattr(cli.subprocess, "run", lambda argv, **kw: _Reply(3, json.dumps(
        {"ok": False, "error": "RuntimeError: no window", "engineLog": "the end of the log"})))
    code, _out, err = run(["slides", str(proj), "--out", str(tmp_path / "out")])
    assert code == cli.EXIT_FAILED
    assert "no window" in err
    assert "the end of the log" in err


# ── captions: a slide's title and about over its picture (native-control 0.50 `capture {caption}`) ──

def _captioned(tmp_path: Path) -> Path:
    proj = _project(tmp_path)
    (proj / "project" / "views").mkdir()
    (proj / "project" / "views" / "south.json").write_text(json.dumps(
        {"title": "From the south", "about": "The view's own words"}), encoding="utf-8")
    (proj / "project" / "presentations" / "main.json").write_text(json.dumps({"presentation": "1.0", "slides": [
        {"view": "overview", "title": "The whole site", "about": "Three photos agree"},
        {"view": "south"},
        {"view": "plain"}]}), encoding="utf-8")
    return proj


def _driver_captions(monkeypatch, out_dir: Path) -> list:
    seen: list = []

    def fake_run(argv, **kw):
        seen.append(json.loads(kw["input"]) if "--captions" in argv else kw.get("input"))
        return _Reply(0, json.dumps({"ok": True, "files": [], "project": {}}))

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    return seen


def test_slides_caption_sends_each_slides_words_or_its_views(tmp_path, monkeypatch):
    proj = _captioned(tmp_path)
    _no_datum(monkeypatch)
    seen = _driver_captions(monkeypatch, tmp_path / "out")
    code, _out, err = run(["slides", str(proj), "--out", str(tmp_path / "out"), "--caption"])
    assert code == cli.EXIT_OK, err
    assert seen == [[{"title": "The whole site", "about": "Three photos agree"},
                     {"title": "From the south", "about": "The view's own words"},
                     None]]
    assert "plain" in err and "without a caption" in err
    # Without the flag the driver is asked for no captions: the pictures stay plain.
    seen.clear()
    code, _out, err = run(["slides", str(proj), "--out", str(tmp_path / "out")])
    assert code == cli.EXIT_OK and seen == [None] and "caption" not in err


def test_slides_caption_refuses_words_the_contract_does_not_take(tmp_path, monkeypatch):
    proj = _captioned(tmp_path)
    _no_datum(monkeypatch)
    seen = _driver_captions(monkeypatch, tmp_path / "out")
    (proj / "project" / "presentations" / "main.json").write_text(json.dumps({"presentation": "1.0", "slides": [
        {"view": "overview", "title": "t", "about": "a" * 401}]}), encoding="utf-8")
    code, _out, err = run(["slides", str(proj), "--out", str(tmp_path / "out"), "--caption"])
    assert code == cli.EXIT_FAILED and "about has 401 characters" in err and seen == []
    assert cli.slide_caption(proj, {"view": "overview", "title": "x" * 120}) == {"title": "x" * 120}
    with pytest.raises(ValueError, match="title has 121 characters"):
        cli.slide_caption(proj, {"view": "overview", "title": "x" * 121})


def test_slides_caption_is_not_offered_on_the_shared_datum(tmp_path, monkeypatch):
    proj = _captioned(tmp_path)
    sent = _no_datum(monkeypatch)
    code, _out, err = run(["slides", str(proj), "--out", str(tmp_path / "out"), "--caption", "--shared"])
    assert code == cli.EXIT_FAILED and "takes no caption yet" in err
    assert sent == []

# ── render: its own engine by default; --shared draws in the Datum on the port, as `datum slides --shared` ──

def _render_report(ran: list):
    def fake_run(argv, **kw):
        ran.append(argv)
        out = Path(argv[argv.index("--out") + 1])
        return _Reply(0, json.dumps({"ok": True, "elements": 1, "triangles": 12, "views": [
            {"side": "iso", "file": str(out / "render_iso.png"), "elementsFile": str(out / "render_iso.elements.json"),
             "elements": 1, "elementsTotal": 1}]}))
    return fake_run


def test_render_uses_an_engine_of_its_own_unless_shared(tmp_path, monkeypatch):
    _project(tmp_path)                                       # keeps a Datum choice
    sent = _no_datum(monkeypatch)
    ran: list = []
    monkeypatch.setattr(cli.subprocess, "run", _render_report(ran))
    code, out, err = run(["render", str(_an_ifc(tmp_path)), "--sides", "iso"])
    assert code == cli.EXIT_OK, err
    assert sent == [] and "--port" not in ran[0] and "engine of this command's own" in out
    # --shared: the running Datum on the port is used and named, nothing started when one listens.
    monkeypatch.setattr(cli, "reachable", lambda port: port == 8799)
    code, out, err = run(["render", str(_an_ifc(tmp_path)), "--sides", "iso", "--shared", "--port", "8799"])
    assert code == cli.EXIT_OK, err
    assert ran[1][ran[1].index("--port") + 1] == "8799" and "the Datum on port 8799" in out
    assert sent == []


def test_render_shared_connect_only_starts_nothing(tmp_path, monkeypatch):
    _project(tmp_path)
    sent = _no_datum(monkeypatch)
    ran: list = []
    monkeypatch.setattr(cli.subprocess, "run", _render_report(ran))
    code, _out, err = run(["render", str(_an_ifc(tmp_path)), "--shared", "--require-running", "--port", "8799"])
    assert code == cli.EXIT_FAILED and "No running Datum reachable on port 8799" in err
    assert sent == [] and ran == []
