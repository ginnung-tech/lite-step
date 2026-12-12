"""A point cloud as few honest samples (tools/survey/cloud.py)."""

import struct

import numpy as np
import pytest

from tools.survey import cloud


def _ply(path, P, rgb=None, binary=True):
    props = "property float x\nproperty float y\nproperty float z\n" + \
            ("property uchar red\nproperty uchar green\nproperty uchar blue\n" if rgb is not None else "")
    head = f"ply\nformat {'binary_little_endian' if binary else 'ascii'} 1.0\nelement vertex {len(P)}\n{props}end_header\n"
    with open(path, "wb") as f:
        f.write(head.encode("ascii"))
        for i, p in enumerate(P):
            if binary:
                f.write(struct.pack("<3f", *p) + (bytes(rgb[i]) if rgb is not None else b""))
            else:
                f.write((" ".join(f"{v:.6f}" for v in p) + (" " + " ".join(map(str, rgb[i])) if rgb is not None else "") + "\n").encode())
    return path


@pytest.mark.parametrize("binary", [True, False])
def test_a_ply_is_read_with_its_colours(tmp_path, binary):
    rng = np.random.default_rng(0)
    P = rng.normal(0, 10, (50, 3)).astype(np.float32)
    rgb = rng.integers(0, 255, (50, 3), dtype=np.uint8)
    got, col = cloud.read_ply(_ply(tmp_path / "c.ply", P, rgb, binary))
    np.testing.assert_allclose(got, P, atol=1e-5)
    np.testing.assert_array_equal(col, rgb)
    assert cloud.read_ply(_ply(tmp_path / "n.ply", P, None, binary))[1] is None


def test_the_upper_skin_is_sampled_once_per_cell_with_its_scatter():
    rng = np.random.default_rng(1)
    xy = rng.random((40000, 2)) * [40, 20]
    z = 10 + 0.2 * xy[:, 0] + rng.normal(0, 0.3, len(xy))               # a tilted roof, 0.3 m of scatter
    rows = cloud.surface_samples(np.column_stack([xy, z]), cell_m=4.0)
    assert len(rows) == 50
    for r in rows:
        assert abs(r["z"] - (10 + 0.2 * r["xy"][0])) < 0.9, r           # the upper skin: above the mean, within it
        assert 0.2 < r["sigma"] < 0.6
        assert r["layers"] == 1
        assert r["n"] > 400
        assert r["sigma"] > 0.3 / np.sqrt(r["n"]) * 5, "the scatter, not the error of a mean"


def test_a_cell_holding_two_heights_says_so():
    rng = np.random.default_rng(2)
    roof = np.column_stack([rng.random((3000, 2)) * 4, 20 + rng.normal(0, 0.1, 3000)])
    floor = np.column_stack([rng.random((3000, 2)) * 4, rng.normal(0, 0.1, 3000)])
    (row,) = cloud.surface_samples(np.concatenate([roof, floor]), cell_m=4.0, top=0.95)
    assert row["layers"] == 2
    assert abs(row["z"] - 20) < 0.5
    assert cloud.surface_samples(roof[:5], cell_m=4.0) == [], "too few points to say anything"


def test_points_go_back_to_their_run():
    from tools.factorgraph import lm, runs
    tie = {"R": lm.so3_exp([0.2, 0.1, -0.4]), "t": np.array([5.0, -3.0, 2.0]), "scale": 12.0}
    x = np.array([[1.0, 2.0, 3.0], [0.0, -1.0, 0.5]])
    site = runs.to_site(runs.tie_value(tie["R"], tie["t"], tie["scale"]), x)
    np.testing.assert_allclose(cloud.to_run(site, tie), x, atol=1e-9)
