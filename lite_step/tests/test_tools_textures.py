"""``lite-step textures`` (tools/textures/cli.py) and the lock it writes (contract ``surfaces`` 1.0).

Offline: Poly Haven's API is replaced by a recorded answer (``fixtures/polyhaven/``, the real
``/info`` and ``/files`` records of ``red_brick``, trimmed) and made-up picture bytes. The last test
asks the live API and is skipped unless ``LITE_STEP_LIVE_POLYHAVEN=1``.
"""
from __future__ import annotations

import copy
import datetime
import hashlib
import importlib.util
import io
import json
import os
import urllib.error
from pathlib import Path

import pytest

from lite_step.surfaces import lock as lockfile

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "polyhaven"
TODAY = datetime.date(2026, 12, 4)


def _load():
    spec = importlib.util.spec_from_file_location("textures_cli_under_test", REPO_ROOT / "tools" / "textures" / "cli.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T = _load()


class FakeApi:
    """Poly Haven as recorded, serving made-up pictures whose md5 and size the files record states."""

    def __init__(self):
        self.info = json.loads((FIXTURES / "red_brick.info.json").read_text(encoding="utf-8"))
        self.files = json.loads((FIXTURES / "red_brick.files.json").read_text(encoding="utf-8"))
        self.blobs: dict[str, bytes] = {}
        for key, by_res in self.files.items():
            for res, by_fmt in by_res.items():
                for fmt, record in by_fmt.items():
                    data = f"{key} {res} {fmt} picture".encode()
                    self.blobs[record["url"]] = data
                    record["md5"] = hashlib.md5(data).hexdigest()
                    record["size"] = len(data)
        self.requests: list = []

    def __call__(self, request):
        self.requests.append(request)
        url = request.full_url
        if url == f"{T.API}/info/red_brick":
            body = json.dumps(self.info).encode()
        elif url == f"{T.API}/files/red_brick":
            body = json.dumps(self.files).encode()
        elif url in self.blobs:
            body = self.blobs[url]
        else:
            raise urllib.error.HTTPError(url, 404, "not found", {}, None)
        return io.BytesIO(body)


@pytest.fixture
def api():
    return FakeApi()


def _add(api, folder, **kw):
    lines: list[str] = []
    entry = T.add("red_brick", folder, opener=api, today=TODAY, log=lines.append, **kw)
    return entry, lines


def test_add_fetches_the_colour_normal_and_arm_maps_with_their_real_size_and_hashes(api, tmp_path):
    folder = tmp_path / "model" / "textures"
    entry, lines = _add(api, folder)

    lock = lockfile.load(folder / "textures.lock.json")
    asset = lock.assets["red_brick"]
    assert asset.size_mm == (1400, 1400), "Poly Haven's dimensions (mm), rounded"
    assert set(asset.files) == {"diff", "nor_gl", "arm"}
    for kind in ("diff", "nor_gl", "arm"):
        file = asset.files[kind]["1k"]
        assert file.path == f"red_brick/red_brick_{kind}_1k.jpg"
        data = (folder / file.path).read_bytes()
        assert file.sha256 == hashlib.sha256(data).hexdigest() and file.bytes == len(data)
    assert (asset.licence, asset.authors, asset.url, asset.added) == (
        "CC0-1.0", ["Rob Tuytel"], "https://polyhaven.com/a/red_brick", "2026-12-04")
    notice = (folder / "NOTICE.md").read_text(encoding="utf-8")
    assert "`red_brick`" in notice and "Powered by Poly Haven" in notice and "Rob Tuytel" in notice
    assert any("Powered by Poly Haven" in line for line in lines)
    assert b"\r" not in (folder / "textures.lock.json").read_bytes()
    assert T.check(folder) == []


def test_every_request_carries_the_one_generic_user_agent(api, tmp_path):
    _add(api, tmp_path)
    agents = {request.get_header("User-agent") for request in api.requests}
    assert agents == {T.USER_AGENT}
    assert "@" not in T.USER_AGENT and "ginnung" not in T.USER_AGENT.lower()
    assert len(api.requests) == 2 + 3, "info, files, then one download per map"


def test_a_download_that_does_not_match_its_md5_is_refused_and_nothing_is_written(api, tmp_path):
    url = api.files["arm"]["1k"]["jpg"]["url"]
    api.blobs[url] = b"a different picture"
    with pytest.raises(T.TexturesError, match="md5"):
        _add(api, tmp_path)
    assert not (tmp_path / "textures.lock.json").exists()


def test_a_texture_without_a_stated_size_needs_size_mm(api, tmp_path):
    del api.info["dimensions"]
    with pytest.raises(T.TexturesError, match="--size-mm"):
        _add(api, tmp_path)
    assert not (tmp_path / "textures.lock.json").exists() and not (tmp_path / "red_brick").exists()
    entry, _ = _add(api, tmp_path, size_mm=(1200, 600))
    assert entry["sizeMm"] == [1200, 600]


def test_an_hdri_or_a_missing_resolution_or_map_is_refused_by_name(api, tmp_path):
    hdri = copy.deepcopy(api)
    hdri.info["type"] = 0
    with pytest.raises(T.TexturesError, match="not a texture"):
        _add(hdri, tmp_path)
    with pytest.raises(T.TexturesError, match="no diff map at 4k"):
        _add(api, tmp_path, resolutions=("4k",))
    with pytest.raises(T.TexturesError, match="unknown map"):
        _add(api, tmp_path, maps=("diff", "normal"))
    with pytest.raises(T.TexturesError, match="HTTP 404"):
        T.add("no_such_texture", tmp_path, opener=api, today=TODAY, log=lambda _l: None)


def test_adding_a_second_resolution_keeps_the_first_and_check_finds_a_changed_file(api, tmp_path):
    _add(api, tmp_path)
    _add(api, tmp_path, resolutions=("2k",), maps=("diff",))
    asset = lockfile.load(tmp_path / "textures.lock.json").assets["red_brick"]
    assert set(asset.files["diff"]) == {"1k", "2k"} and set(asset.files["arm"]) == {"1k"}
    (tmp_path / "red_brick" / "red_brick_arm_1k.jpg").write_bytes(b"edited")
    assert T.check(tmp_path) == ["red_brick: arm 1k: red_brick/red_brick_arm_1k.jpg does not match its sha256"]


def test_the_command_line_writes_under_model_textures(api, tmp_path, monkeypatch, capsys):
    (tmp_path / "model").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(T.urllib.request, "urlopen", api)
    assert T.main(["add", "red_brick", "--maps", "diff"]) == 0
    assert (tmp_path / "model" / "textures" / "red_brick" / "red_brick_diff_1k.jpg").is_file()
    assert T.main(["check"]) == 0
    (tmp_path / "model" / "textures" / "red_brick" / "red_brick_diff_1k.jpg").unlink()
    assert T.main(["check"]) == 1
    assert "missing file red_brick/red_brick_diff_1k.jpg" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        T.main(["add", "red_brick", "--size-mm", "12,x"])


@pytest.mark.parametrize("change, path", [
    (lambda d: d.update(extra=1), "extra"),
    (lambda d: d["assets"]["red_brick"].update(sizeMm=[0, 600]), "assets.red_brick.sizeMm"),
    (lambda d: d["assets"]["red_brick"]["files"].pop("diff"), "assets.red_brick.files"),
    (lambda d: d["assets"]["red_brick"]["files"]["diff"]["1k"].update(path="../x.jpg"), "assets.red_brick.files.diff.1k.path"),
    (lambda d: d["assets"]["red_brick"].pop("authors"), "assets.red_brick.authors"),
])
def test_the_lock_refuses_what_the_contract_refuses_and_names_the_field(api, tmp_path, change, path):
    _add(api, tmp_path)
    doc = json.loads((tmp_path / "textures.lock.json").read_text(encoding="utf-8"))
    change(doc)
    with pytest.raises(lockfile.LockError) as caught:
        lockfile.loads(json.dumps(doc))
    assert caught.value.path == path


@pytest.mark.skipif(os.environ.get("LITE_STEP_LIVE_POLYHAVEN") != "1",
                    reason="asks the live Poly Haven API; set LITE_STEP_LIVE_POLYHAVEN=1 to run it")
def test_live_poly_haven_red_brick(tmp_path):
    entry = T.add("red_brick", tmp_path, maps=("diff",), log=lambda _l: None)
    assert entry["sizeMm"][0] > 0 and entry["authors"]
    assert T.check(tmp_path) == []
