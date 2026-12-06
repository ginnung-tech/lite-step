"""tools/survey/relate.py and intake's `sameAs` (survey 1.8): copies, crops and mirrors of one photo are said.

The photo is made here: a textured scene, so a crop or a flip is findable and two different scenes are not alike.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
cv2 = pytest.importorskip("cv2")

from tools.survey.intake import add_source  # noqa: E402

NOW = "2026-12-06T12:00:00Z"


def scene_photo(seed: int, w: int = 900, h: int = 600) -> np.ndarray:
    """A photo-like picture: smooth light, a few shapes, grain. Different seeds are different scenes."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        img[..., c] = 90 + 60 * np.sin(xx / (70 + 20 * c + seed)) * np.cos(yy / (55 + seed % 7))
    for _ in range(14):
        x0, y0 = int(rng.integers(0, w - 80)), int(rng.integers(0, h - 80))
        x1, y1 = x0 + int(rng.integers(30, 200)), y0 + int(rng.integers(30, 160))
        cv2.rectangle(img, (x0, y0), (x1, y1), [float(v) for v in rng.integers(20, 240, 3)], -1)
    img += rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def save(path: Path, img: np.ndarray, **kw) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, kw["quality"]] if "quality" in kw else []
    assert cv2.imwrite(str(path), img, params)
    return path


def same_as(tmp: Path, sid: str) -> dict | None:
    table = json.loads((tmp / "survey" / "sources.json").read_text(encoding="utf-8"))
    return next(e for e in table["sources"] if e["id"] == sid).get("sameAs")


def test_a_resized_reencoded_copy_and_a_mirror_are_said_and_another_scene_is_not(tmp_path):
    photo = scene_photo(1)
    add_source(tmp_path, save(tmp_path / "in/original.png", photo), kind="photo", title="Original", now=NOW,
               source_id="original")
    smaller = cv2.resize(photo, (450, 300), interpolation=cv2.INTER_AREA)
    add_source(tmp_path, save(tmp_path / "in/web.jpg", smaller, quality=70), kind="photo", title="Web copy", now=NOW,
               source_id="web")
    add_source(tmp_path, save(tmp_path / "in/flipped.jpg", photo[:, ::-1], quality=90), kind="photo", title="Curated",
               now=NOW, source_id="curated")
    add_source(tmp_path, save(tmp_path / "in/other.jpg", scene_photo(2)), kind="photo", title="Other", now=NOW,
               source_id="other")
    web = same_as(tmp_path, "web")
    assert web is not None and web["how"] == "copy" and web["source"] == "original" and web["by"] == "heimdal"
    assert web["diff"] <= 6.0
    curated = same_as(tmp_path, "curated")
    assert curated is not None and curated["how"] == "mirror" and curated["source"] in ("original", "web")
    assert same_as(tmp_path, "other") is None
    assert same_as(tmp_path, "original") is None  # the first of them names nothing


def test_a_crop_is_found_where_it_was_cut_and_the_whole_photo_after_it_says_uncropped(tmp_path):
    photo = scene_photo(3, 1200, 800)
    box = (420, 180, 980, 600)
    crop = photo[box[1]:box[3], box[0]:box[2]]
    add_source(tmp_path, save(tmp_path / "in/whole.png", photo), kind="photo", title="Whole", now=NOW, source_id="whole")
    add_source(tmp_path, save(tmp_path / "in/entrance.jpg", crop, quality=85), kind="photo", title="Entrance", now=NOW,
               source_id="entrance")
    got = same_as(tmp_path, "entrance")
    assert got is not None and got["how"] == "crop" and got["source"] == "whole" and got["diff"] < 0.08
    assert all(abs(a - b) <= 30 for a, b in zip(got["cropPx"], box)), got["cropPx"]  # in the whole photo's pixels

    other = tmp_path / "second"
    add_source(other, save(tmp_path / "in2/entrance.png", crop), kind="photo", title="Entrance", now=NOW,
               source_id="entrance")
    add_source(other, save(tmp_path / "in2/whole.jpg", photo, quality=90), kind="photo", title="Whole", now=NOW,
               source_id="whole")
    later = same_as(other, "whole")
    assert later is not None and later["how"] == "uncropped" and later["source"] == "entrance"
    assert all(abs(a - b) <= 30 for a, b in zip(later["cropPx"], box)), later["cropPx"]  # in this photo's pixels


def test_drawings_and_illustrations_are_not_compared(tmp_path):
    photo = scene_photo(4)
    add_source(tmp_path, save(tmp_path / "in/a.png", photo), kind="photo", title="A", now=NOW, source_id="a")
    add_source(tmp_path, save(tmp_path / "in/b.png", photo[:, ::-1]), kind="elevation", title="B", now=NOW, source_id="b")
    add_source(tmp_path, save(tmp_path / "in/c.png", photo[::-1, ::-1]), kind="sketch", title="C", now=NOW, source_id="c",
               illustrative=True)
    assert same_as(tmp_path, "b") is None and same_as(tmp_path, "c") is None
