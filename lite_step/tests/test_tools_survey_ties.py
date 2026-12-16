"""Surface ties (B6): a camera slid round a ball keeps its outline but not its ties."""

from __future__ import annotations

import numpy as np
import pytest

from tools.factorgraph import graph as G
from tools.factorgraph import se3
from tools.survey import parts, ties

K = np.array([[1200.0, 0.0, 640.0], [0.0, 1200.0, 480.0], [0.0, 0.0, 1.0]])
CENTRE, RADIUS = np.array([0.0, 0.0, 1.0]), 3.0
BALL = np.array(parts.sphere(CENTRE, RADIUS))


def _camera(az_deg, dist=18.0, height=2.0):
    a = np.radians(az_deg)
    c = np.array([dist * np.cos(a), dist * np.sin(a), height])
    return se3.look_at(c, CENTRE), c


def _slid(R, c, deg):
    """The camera turned round the ball's vertical axis: the ball looks the same from there."""
    a = np.radians(deg)
    Z = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    return Z @ R, CENTRE + Z @ (c - CENTRE)


def _project(R, c, X):
    q = (np.atleast_2d(X) - c) @ R
    return q[:, :2] / q[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]


def _ties(Ra, ca, Rb, cb, n=400, seed=0):
    """Exact matches: spots on the ball above the ground that both cameras see first."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    X = CENTRE + RADIUS * d / np.linalg.norm(d, axis=1, keepdims=True)
    X = X[X[:, 2] > 0.2]
    a = _project(Ra, ca, X)
    seen = np.linalg.norm(parts.surface_hit(BALL, Ra, ca, K, a) - X, axis=1) < 1e-6
    b = _project(Rb, cb, X)
    seen &= np.linalg.norm(parts.surface_hit(BALL, Rb, cb, K, b) - X, axis=1) < 1e-6
    return a[seen], b[seen]


def test_an_exact_tie_has_no_error_and_a_camera_slid_round_the_ball_keeps_its_outline_but_not_its_ties():
    Ra, ca = _camera(0)
    Rb, cb = _camera(30)
    a, b = _ties(Ra, ca, Rb, cb)
    assert len(a) > 30
    assert np.abs(parts.tie_gap(BALL, Ra, ca, K, Rb, cb, K, a, b)).max() < 1e-6
    Rs, cs = _slid(Rb, cb, 0.76)                     # L3's photo-04 was this far off
    dirs = parts.directions(16)
    np.testing.assert_allclose(parts.support(BALL, Rs, cs, K, dirs), parts.support(BALL, Rb, cb, K, dirs),
                               atol=1e-6, err_msg="the outline cannot see the slide")
    e = parts.tie_gap(BALL, Ra, ca, K, Rs, cs, K, a, b).reshape(-1, 2)
    gap = np.linalg.norm(e, axis=1)
    assert np.median(gap) > 1.0 and gap.max() > 2.5, "the ties see it: 1.7 px median at 18 m, against sub-pixel ties"


def test_a_ray_that_misses_the_ball_is_a_large_constant_not_a_slope():
    Ra, ca = _camera(0)
    Rb, cb = _camera(30)
    e = parts.tie_gap(BALL, Ra, ca, K, Rb, cb, K, [[5.0, 5.0]], [[600.0, 400.0]])
    assert e.tolist() == [2400.0, 2400.0]


def test_ties_bring_back_a_camera_slid_round_the_ball():
    Ra, ca = _camera(0)
    Rb, cb = _camera(30)
    a, b = _ties(Ra, ca, Rb, cb)
    a = a + np.random.default_rng(1).normal(0, 0.3, a.shape)
    Rs, cs = _slid(Rb, cb, 2.0)
    g = G.Graph()
    g.add_node(G.Node("ball", "arc_part", [], {"v": BALL.tolist()}))
    g.add_factor(G.Factor("ball/held", "part_prior", ["ball"], {"value": BALL.tolist()}, [1e-6] * 11, "test"))
    g.add_node(G.Node("a", "camera_pose", [], {"R": Ra.tolist(), "c": ca.tolist()}))
    g.add_factor(G.Factor("a/held", "gauge_prior", ["a"], {"R": Ra.tolist(), "c": ca.tolist()},
                          [1e-7] * 3 + [1e-6] * 3, "test"))
    g.add_node(G.Node("b", "camera_pose", [], {"R": Rs.tolist(), "c": cs.tolist()}))
    out = ties.add_ties(g, id="tie/a-b", part="ball", camera_a="a", camera_b="b", Ka=K, Kb=K, a=a, b=b,
                        sigma=0.5, sigma_reason="test: 0.3 px noise on a")
    assert out["rows"] == 2 * len(a)
    sol = G.solve(g, marquardt=True)
    R, c = np.asarray(sol.estimates["b"]["R"]), np.asarray(sol.estimates["b"]["c"])
    turn = np.degrees(np.arccos(np.clip((np.trace(R.T @ Rb) - 1) / 2, -1, 1)))
    assert turn < 0.05 and np.linalg.norm(c - cb) < 0.03, (turn, np.linalg.norm(c - cb))


def test_match_agrees_with_a_known_homography_and_keeps_one_match_per_spacing():
    import cv2
    rng = np.random.default_rng(3)
    img = cv2.GaussianBlur((rng.random((480, 640)) * 255).astype(np.uint8), (0, 0), 2.0)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    H = np.array([[0.97, 0.05, 12.0], [-0.04, 1.01, -8.0], [2e-5, -1e-5, 1.0]])
    warped = cv2.warpPerspective(img, H, (640, 480))
    m = ties.match(img, warped, spacing_px=25.0)
    assert m["kept"] >= 30 and m["afterRansac"] >= m["kept"]
    pb = cv2.perspectiveTransform(m["a"].reshape(-1, 1, 2), H).reshape(-1, 2)
    assert np.median(np.linalg.norm(pb - m["b"], axis=1)) < 0.5
    d = np.linalg.norm(m["a"][:, None] - m["a"][None], axis=2) + np.eye(len(m["a"])) * 1e9
    assert d.min() >= 25.0
    assert m["method"] == "sift ratio 0.75, RANSAC F 1 px, one per 25 px"


def test_a_tie_sigma_without_its_reason_is_refused():
    g = G.Graph()
    with pytest.raises(ValueError, match="reason"):
        ties.add_ties(g, id="t", part="p", camera_a="a", camera_b="b", Ka=K, Kb=K, a=[[1.0, 2.0]], b=[[1.0, 2.0]],
                      sigma=1.0, sigma_reason=" ")


def test_screen_drops_a_match_to_another_spot_and_keeps_those_a_slid_camera_still_sees():
    Ra, ca = _camera(0)
    Rb, cb = _camera(30)
    a, b = _ties(Ra, ca, Rb, cb)
    wrong = b[::-1][:5] + [40.0, -25.0]                  # on the epipolar line or not: another spot
    A, B = np.r_[a, a[:5]], np.r_[b, wrong]
    Rs, cs = _slid(Rb, cb, 0.76)                         # the outline fit's camera, off as L3's were
    out = ties.screen(BALL, Ra, ca, K, Rs, cs, K, A, B)
    assert out["dropped"] == 5 and out["kept"] == len(a)
    np.testing.assert_allclose(out["a"], a)


def test_the_contract_fixtures_tie_loads_counts_two_rows_a_match_and_refuses_a_sigma_per_match():
    import copy
    import json
    from pathlib import Path
    from tools.factorgraph import document as D
    doc = json.loads((Path(__file__).parent / "fixtures" / "factor-graph" / "graph_staged.json").read_text(
        encoding="utf-8"))
    tie = next(f for f in doc["factors"] if f["type"] == "surface_tie")
    assert D._rows(tie) == 2 * len(tie["measurement"]["a"])
    g = D.from_document(doc)
    assert any(f.type == "surface_tie" for f in g.factors)
    bad = copy.deepcopy(doc)
    next(f for f in bad["factors"] if f["type"] == "surface_tie")["sigma"] = [1.0] * len(tie["measurement"]["a"])
    assert any("sigmas for" in e for e in D.validate(bad))
