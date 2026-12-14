"""tools/factorgraph/report.py: a factor-graph document as a page of its solve, and the check that says when the input
cannot be drawn or is suspect."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("scipy")

from tools.factorgraph import report as R

FIX = Path(__file__).resolve().parent / "fixtures" / "factor-graph"


def _tower() -> dict:
    return json.loads((FIX / "graph_tower.json").read_text(encoding="utf-8"))


def _page_data(page: Path) -> dict:
    m = re.search(r"const D = (\{.*?\});\n", page.read_text(encoding="utf-8"), re.S)
    assert m, "the page holds its data"
    return json.loads(m.group(1))


def _with_pixel_rows(doc: dict, copies: int, noise_px: float) -> dict:
    """The tower graph with its one reprojection factor repeated ``copies`` times, every other copy moved by
    ``noise_px`` in u and v."""
    doc = copy.deepcopy(doc)
    rep = next(f for f in doc["factors"] if f["type"] == "reprojection")
    for k in range(copies):
        f = copy.deepcopy(rep)
        f["id"] = f"{rep['id']}#{k}"
        s = noise_px if k % 2 else -noise_px
        f["measurement"] = [rep["measurement"][0] + s, rep["measurement"][1] - s]
        doc["factors"].append(f)
    return doc


def test_a_page_shows_the_solve_it_was_made_from(tmp_path):
    page, data = R.write(FIX / "graph_tower.json", tmp_path / "tower.html")
    assert data["usable"] is True
    shown = _page_data(page)
    assert shown["usable"] is True and shown["title"] == data["title"]
    # every factor's cost adds up to the solver's own, and the unknowns are 6 per camera and every number elsewhere
    assert sum(f["cost"] for f in shown["factors"]) == pytest.approx(shown["solve"]["cost"], rel=1e-9, abs=1e-12)
    doc = _tower()
    want = sum(6 if n["type"] == "camera_pose" else len(n["value"].get("v", n["value"].get("p"))) for n in doc["nodes"])
    assert want == 16
    assert shown["solve"]["unknowns"] == want
    assert {f["name"] for f in shown["families"]} == {f["type"] for f in doc["factors"]}
    # the tower fixture has no gauge: no sigmas, and the page says why
    assert any(p.startswith("no sigmas on the results") for p in shown["problems"])


def test_a_result_file_is_not_a_graph_and_the_page_says_only_that(tmp_path):
    res = tmp_path / "run" / "result.json"
    res.parent.mkdir()
    res.write_text(json.dumps({"version": "1.0", "cameras": {}, "shape": {}, "solve": {}}), encoding="utf-8")
    out = tmp_path / "page.html"
    assert R.main([str(res), "--out", str(out)]) == 1
    shown = _page_data(out)
    assert shown["usable"] is False and "nodes" not in shown
    assert shown["problems"] == ["result.json is not a factor-graph document (no nodes and factors); it holds: "
                                 "version, cameras, shape, solve"]
    # a run folder without a graph: the same kind of page, naming the count
    assert R.main([str(res.parent), "--out", str(out)]) == 1
    assert "0 graph.json files" in _page_data(out)["problems"][0]


def test_a_folder_holding_one_graph_is_read(tmp_path):
    (tmp_path / "round" / "deep").mkdir(parents=True)
    (tmp_path / "round" / "deep" / "graph.json").write_text(json.dumps(_tower()), encoding="utf-8")
    _, data = R.write(tmp_path / "round", tmp_path / "p.html")
    assert data["usable"] is True and data["source"]["graph"].endswith("deep/graph.json")
    bad = _tower()
    for f in bad["factors"]:
        f["enabled"] = False
    (tmp_path / "off.json").write_text(json.dumps(bad), encoding="utf-8")
    _, data = R.write(tmp_path / "off.json", tmp_path / "p.html")
    assert data["usable"] is False and "none is enabled" in data["problems"][0]


def test_pixels_that_fit_far_inside_their_sigma_are_named_and_honest_ones_are_not(tmp_path):
    exact = tmp_path / "exact.json"
    exact.write_text(json.dumps(_with_pixel_rows(_tower(), 5, 0.0)), encoding="utf-8")
    _, data = R.write(exact, tmp_path / "a.html")
    assert any(p.startswith("reprojection: 12 rows fit to") for p in data["problems"]), data["problems"]
    noisy = tmp_path / "noisy.json"
    noisy.write_text(json.dumps(_with_pixel_rows(_tower(), 5, 2.0)), encoding="utf-8")
    _, data = R.write(noisy, tmp_path / "b.html")
    assert data["usable"] is True
    assert not any(p.startswith("reprojection:") for p in data["problems"]), data["problems"]


def test_a_photo_name_and_a_title_stay_what_they_are(tmp_path):
    doc = _tower()
    cam = next(n["id"] for n in doc["nodes"] if n["type"] == "camera_pose")
    new = cam.rsplit("/", 1)[0] + "/v#1" if "/" in cam else "v#1"
    text = json.dumps(doc).replace(json.dumps(cam), json.dumps(new))
    (tmp_path / "g.json").write_text(text, encoding="utf-8")
    (tmp_path / "ph").mkdir()
    (tmp_path / "ph" / "v#1.png").write_bytes(b"\x89PNG")
    page, data = R.write(tmp_path / "g.json", tmp_path / "out" / "p.html", photos=tmp_path / "ph",
                         title="<!--<script>")
    assert next(n["photo"] for n in data["nodes"] if n["id"] == new) == "../ph/v%231.png"
    html = page.read_text(encoding="utf-8")
    assert html.count("<script>") == 1 and "<!--<script>" not in html
    assert _page_data(page)["title"] == "<!--<script>"
