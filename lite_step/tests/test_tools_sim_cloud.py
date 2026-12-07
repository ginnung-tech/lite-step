"""A ``cloud`` (sim-solver 1.11): points per frame with a value, owned by rooms and elements.

The writer (``tools/sim/cloud.py``) and the check (``tools/sim/records.py``) against the contract's fixture
``warm-wall`` and against clouds written here.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tools.sim.cloud import Box, Cloud, Value, box_around, upright_axes  # noqa: E402
from tools.sim.records import SimError, check_result, read_npy  # noqa: E402

CONTRACT = Path(__file__).resolve().parent / "fixtures" / "sim-solver"


def _record(item: dict, frames: int) -> dict:
    return {"result": "1.0", "runId": "run-0123456789ab", "title": "A cloud",
            "sim": {"solver": "ginnung.test", "version": "0.1.0", "solverSha256": "0" * 64, "level": "experimental",
                    "method": "by hand", "scenario": "cloud", "scenarioSha256": "0" * 64, "modelCommit": "0" * 40,
                    "inputsSha256": "0" * 64, "device": "cpu", "wallS": 0.0},
            "frame": "z-up", "units": "m", "time": {"t0": 0.0, "dt": 1.0, "frames": frames, "complete": True},
            "compression": "none", "grid": None, "items": [item]}


def _room_and_wall() -> Cloud:
    cloud = Cloud("heat", [Value("t", "temperature", "degC", tolerance=0.5)])
    cloud.room("space:room", None, [0, 0, 0], [4, 3, 2.5], [[0, 0], [4, 0], [4, 3], [0, 3]])
    cloud.element("wall:south", "0wall", box_around(np.array([[0, -0.3, 0], [4, 0, 2.5]]), upright_axes([0, -1, 0])))
    return cloud


def _write(tmp_path: Path, cloud: Cloud, frames: int) -> Path:
    item = cloud.write(tmp_path)
    (tmp_path / "result.json").write_text(json.dumps(_record(item, frames)), encoding="utf-8")
    return tmp_path


def test_the_contracts_fixture_checks_and_its_last_frame_repeats():
    checked = check_result(CONTRACT / "warm-wall")
    assert checked["record"]["items"][0]["kind"] == "cloud"
    assert (CONTRACT / "warm-wall" / "volume" / "points" / "00001.npy").is_file()
    assert not (CONTRACT / "warm-wall" / "volume" / "points" / "00002.npy").exists(), "frame 2 has no files: it repeats frame 1"
    owners = json.loads((CONTRACT / "warm-wall" / "volume" / "owners.json").read_text(encoding="utf-8"))
    raw = read_npy(CONTRACT / "warm-wall" / "volume" / "points" / "00000.npy")
    own = read_npy(CONTRACT / "warm-wall" / "volume" / "owner" / "00000.npy")
    box = Box(np.array(owners[0]["origin"]), np.array(owners[0]["axes"]), np.array(owners[0]["sizeM"]))
    assert int(own[6]) == 0 and box.place(raw[6]) == pytest.approx([2.0, 1.5, 1.25], abs=1e-4), "point 6 is the room's middle"


def test_a_frame_that_changes_less_than_the_tolerance_repeats_and_the_result_checks(tmp_path):
    cloud = _room_and_wall()
    pts = np.array([[2.0, 1.5, 1.25], [1.0, -0.15, 1.25]])
    own = np.array([0, 1])
    assert cloud.frame(pts, own, {"t": np.array([20.0, 5.0])}) is True
    assert cloud.frame(pts, own, {"t": np.array([20.2, 5.4])}) is False, "within 0.5 °C: the frame before holds"
    assert cloud.frame(pts, own, {"t": np.array([20.0, 6.0])}) is True, "1 °C from the last frame written: new files"
    assert cloud.frame(pts[:1], own[:1], {"t": np.array([20.0])}) is True, "fewer points: new files"
    root = _write(tmp_path, cloud, 4)
    assert sorted(p.name for p in (root / "heat" / "points").iterdir()) == ["00000.npy", "00002.npy", "00003.npy"]
    item = check_result(root)["record"]["items"][0]
    assert item["values"][0]["range"] == pytest.approx([5.0, 20.0])
    assert read_npy(root / "heat" / "points" / "00003.npy").shape == (1, 3), "N changes from frame to frame"


def test_a_point_is_stored_across_its_owners_box_and_read_back_where_it_was(tmp_path):
    cloud = _room_and_wall()
    wall = cloud.boxes[1]
    assert wall.size == pytest.approx([4.0, 0.3, 2.5]), "the wall's box: along it, through it, up"
    at = np.array([[1.0, -0.15, 1.25], [3.0, 0.0, 2.0]])
    assert wall.place(wall.raw(at)) == pytest.approx(at, abs=wall.size.max() / 65535 * 2)
    assert wall.raw(np.array([[9.0, 9.0, 9.0]])).max() == 65535, "a point outside its box is clipped onto it"


def test_a_roof_keeps_the_models_axes_and_a_wall_turns_with_its_face():
    assert upright_axes([0, 0, 1]) == pytest.approx(np.eye(3))
    axes = upright_axes([0.6, 0.8, 0.1])
    assert axes[1] == pytest.approx([0.6, 0.8, 0.0]) and axes[2] == pytest.approx([0, 0, 1])
    assert np.abs(axes @ axes.T - np.eye(3)).max() < 1e-12


def _broken(tmp_path: Path, change) -> str:
    shutil.copytree(CONTRACT / "warm-wall", tmp_path / "r")
    change(tmp_path / "r")
    with pytest.raises(SimError) as refused:
        check_result(tmp_path / "r")
    return refused.value.path


def test_a_frame_with_some_but_not_all_of_its_files_is_refused(tmp_path):
    assert _broken(tmp_path, lambda r: (r / "volume" / "t" / "00001.npy").unlink()) == "items[0] frame 1"


def test_frame_0_without_its_files_is_refused(tmp_path):
    def drop(r: Path) -> None:
        for name in ("points", "owner", "t"):
            (r / "volume" / name / "00000.npy").unlink()
    assert _broken(tmp_path, drop) == "items[0] frame 0"


def test_an_owner_index_past_the_owners_is_refused(tmp_path):
    def two_owners_only(r: Path) -> None:
        owners = json.loads((r / "volume" / "owners.json").read_text(encoding="utf-8"))
        (r / "volume" / "owners.json").write_text(json.dumps(owners[:1]), encoding="utf-8")
    assert _broken(tmp_path, two_owners_only) == "volume/owner/00000.npy", "the wall's points name an owner no longer listed"

@pytest.mark.parametrize("edit, path", [
    (lambda o: o[0].update({"in": "model"}), "items[0].owners[0].in"),
    (lambda o: o[1].update({"outline": [[0, 0], [1, 0], [1, 1]]}), "items[0].owners[1].outline"),
    (lambda o: o[0].update({"axes": [[1, 0, 0], [1, 0, 0], [0, 0, 1]]}), "items[0].owners[0].axes"),
    (lambda o: o[0].update({"sizeM": [4, 0, 2.5]}), "items[0].owners[0].sizeM"),
    (lambda o: o[0].update({"first": 0}), "items[0].owners[0].first"),
], ids=["the whole model as an owner", "an outline on an element", "axes not square", "a box of no depth", "a samples key"])
def test_an_owner_that_breaks_the_contract_is_refused_at_its_key(tmp_path, edit, path):
    def change(r: Path) -> None:
        owners = json.loads((r / "volume" / "owners.json").read_text(encoding="utf-8"))
        edit(owners)
        (r / "volume" / "owners.json").write_text(json.dumps(owners), encoding="utf-8")
    assert _broken(tmp_path, change) == path
