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

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tools.datum import cli, locate  # noqa: E402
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


def fake_source(root: Path) -> Path:
    for m in locate.SOURCE_MARKERS:
        (root / m).parent.mkdir(parents=True, exist_ok=True)
        (root / m).write_text("", encoding="utf-8")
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
