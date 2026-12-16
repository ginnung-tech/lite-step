"""The rubber-ducky review of a solved factor graph (tools/factortest/README.md "Review: the rubber-ducky flow"): every piece of evidence and what it
contributes, as a Ginnung Datum presentation (tools/duck), and the same slides as pictures for an agent to look at.

One slide per photo, looking through the photo's solved camera with the model half over it:

- a circle at every detected corner (green: inside the 99% chi-squared gate; red: outside);
- a line from the detected corner to where the solved graph projects that point: the residual, drawn
  ``MAGNIFY`` times longer than it is (residuals of a good solve are a fraction of a pixel);
- the about text: the photo's factors, its share of the total chi-squared, its largest whitened residual, all
  read from solution.json.

Then one slide standing back over the scene: every point with its 1-sigma size from the covariance, and the
control points with their residuals.

Every figure is read from the records (evidence.json, solution.json), never typed (tools/duck's rule). The
reviewer (Heimdal, or the agent running the factor test harness) looks at every slide's picture and says
whether the graph and the model are as good as they can be; if not, it changes one thing and runs again.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.factorgraph import se3

MAGNIFY = 20.0
CHI2_99_1 = 6.634896601021214   # chi-squared, 1 dof, 99%: the gate for one whitened row


def _survey_camera(R_project_cam, c, K, w, h) -> dict:
    """A duck/survey perspective camera from a solved ``camera_pose`` (``R_project_cam``: camera to project, OpenCV
    axes, not a world-to-camera rotation), its centre and K: ``tools.duck.graph_camera``, which also moves K's
    principal point half a pixel into the survey camera's pixel convention."""
    from tools.duck import graph_camera

    return graph_camera(np.asarray(R_project_cam), c, K, (w, h))


TRACED = 4
VIEW_NOTES = 200   # tools/duck: a view holds at most 200 notes
#: How large a callout's text is on the slide, as a share of the screen: Datum writes a callout at 1.3 times its
#: text size (18 px, 26 px in the sketch look; ginnung-native engine/ui/overlay_layer.gd), baseline at the anchor,
#: left-aligned. Measured on the 1920 x 1080 slide at the sketch size (34 px), the larger: a character is at most
#: 0.0105 of the width, a line 0.045 of the height (ascent 0.034 above the baseline). The figure is laid out with
#: these, so no two of its texts overlap and none runs off the picture.
CALLOUT_CHAR, CALLOUT_LINE, CALLOUT_ASCENT, SCREEN_MARGIN = 0.0105, 0.045, 0.034, 0.01


def callout_box(text: str, x: float, y: float) -> tuple[float, float, float, float]:
    """The screen box (x0, y0, x1, y1) a callout's text takes, anchored at (x, y) (its baseline's left end)."""
    return x, y - CALLOUT_ASCENT, x + len(text) * CALLOUT_CHAR, y + CALLOUT_LINE - CALLOUT_ASCENT


def _corners_that_fit(items: list[dict], plot_notes: int) -> list[dict]:
    """The corners a photo's view can annotate: a view holds at most VIEW_NOTES notes, the box plot's first, then
    two per corner (its circle and its residual), the largest residuals first when they do not all fit."""
    return sorted(items, key=lambda i: i["err"], reverse=True)[:max(0, (VIEW_NOTES - plot_notes) // 2)]


def residual_figure(items: list[dict], gate_px: float | None, *, what: str = "corner",
                    traced: int = TRACED) -> tuple[list[dict], set]:
    """A photo's residuals as a one-sided needle on the screen right of the photo, and its ``traced`` largest
    joined by a leader to a ring around their place in the world. Returns (notes, the traced items' ``point``s).

    Residuals here are distances (never negative), so the figure is one-sided: a needle from 0 up to the
    largest ordinary value (Tukey's upper whisker), a tick at the median (orange-brown) and at the 75th
    percentile, a short tick per outlier above. The figure, the leaders and the rings at their ends come from
    the one list, so a leader always ends at a ring of its own colour: a deck written by hand coloured its
    rings by one rule and traced its leaders by another (L5, photo-07), and one leader ended at no ring.
    Each item: ``err`` (>= 0), ``world`` (the measured place), ``point`` (its name). Callers draw no ring of
    their own for a traced item. Measured marks are places, figures stand on the screen."""
    from tools.duck import circle, line, note, at
    from tools.factorgraph import plots

    def P(fx: float, fy: float) -> dict:
        return at(screen=(min(max(fx, 0.0), 1.0), min(max(fy, 0.0), 1.0)))

    errs = [abs(float(i["err"])) for i in items]
    t = plots.tukey(errs)
    if t is None:
        return [note(f"no residuals of a {what} in this photo", screen=(0.7, 0.1))], set()
    top = plots._nice_top(max(t["max"], gate_px or 0.0))
    worst = sorted(items, key=lambda i: abs(float(i["err"])), reverse=True)[:traced]
    labels = [f"{it['point']} {abs(float(it['err'])):.2f}" for it in worst]
    # the needle stands far enough from the right edge for its widest label to fit beside it
    widest = max((len(s) for s in labels), default=0) * CALLOUT_CHAR
    x, half = min(0.92, 1.0 - SCREEN_MARGIN - 0.012 - widest), 0.008
    y0 = 0.85
    y1 = y0 - 0.6

    def y(v: float) -> float:
        return y0 - (y0 - y1) * min(max(v / top, 0.0), 1.0)

    def seg(a, b, tone="neutral"):
        return line(P(*a), P(*b), tone=tone)

    def left_of(text: str, gap: float = 0.015) -> float:       # a text that ends ``gap`` left of the needle
        return max(SCREEN_MARGIN, x - gap - len(text) * CALLOUT_CHAR)

    def fit_right(text: str, at: float) -> float:              # a text that starts at ``at`` unless it would run off
        return max(SCREEN_MARGIN, min(at, 1.0 - SCREEN_MARGIN - len(text) * CALLOUT_CHAR))

    head = [f"residual per {what}, px (n={t['n']})", "needle: 0 to the largest ordinary value",
            "ticks: median, 75 %"]
    out = [note(h, screen=(fit_right(h, x - 0.07), y1 - (len(head) - k) * CALLOUT_LINE - 0.01))
           for k, h in enumerate(head)]
    out += [note(f"{top:g}", screen=(left_of(f"{top:g}"), y1 + 0.012)), note("0", screen=(left_of("0"), y0 + 0.012)),
            seg((x - half, y0), (x + half, y0)),
            seg((x, y0), (x, y(t["high"]))),
            seg((x - half, y(t["q3"])), (x + half, y(t["q3"]))),
            seg((x - 1.5 * half, y(t["median"])), (x + 1.5 * half, y(t["median"])), tone="load")]
    out += [seg((x - half / 2, y(v)), (x + half / 2, y(v))) for v in t["outliers"][:40]]
    if gate_px is not None:
        text = f"99% gate {gate_px:.2f}"
        # beside its tick, left of the needle, clear of the top and 0 labels
        gy = min(max(y(gate_px) + 0.012, y1 + 0.012 + CALLOUT_LINE), y0 + 0.012 - CALLOUT_LINE)
        out += [seg((x - 0.018, y(gate_px)), (x + 0.018, y(gate_px)), tone="warning"),
                note(text, screen=(left_of(text, 0.022), gy), tone="warning")]
    # a column of labels right of the needle, a line apart, kept on the picture
    ys, prev = [], -1.0
    for it in worst:
        prev = max(y(abs(float(it["err"]))) + 0.012, prev + CALLOUT_LINE)
        ys.append(prev)
    over = (ys[-1] + CALLOUT_LINE - CALLOUT_ASCENT) - (1.0 - SCREEN_MARGIN) if ys else 0.0
    ys = [v - max(over, 0.0) for v in ys]
    for it, text, ly in zip(worst, labels, ys):
        e = abs(float(it["err"]))
        # the warning colour is for what is out of the ordinary: beyond the gate, or beyond the needle's reach
        tone = "warning" if (gate_px is not None and e > gate_px) or e > t["high"] else "neutral"
        out += [circle(screen=(x, y(e)), tone=tone),
                line(P(x, y(e)), at(world=it["world"]), tone=tone),
                circle(world=it["world"], tone=tone),
                note(text, screen=(x + 0.012, ly), tone=tone)]
    return out, {it["point"] for it in worst}


def _box_plot_on_screen(items: list[dict], gate_px: float | None) -> list[dict]:
    """The figure of ``residual_figure`` alone (its notes)."""
    return residual_figure(items, gate_px)[0]


def _lift(K, R, c, px, depth: float) -> list[float]:
    """The place on the ray through ``px`` (corner-convention pixels) at ``depth`` along the camera's axis (project frame)."""
    ray = np.linalg.solve(np.asarray(K, dtype=np.float64), np.array([px[0], px[1], 1.0]))
    return (np.asarray(c, dtype=np.float64) + np.asarray(R, dtype=np.float64) @ (ray * depth)).tolist()


def _photo_rows(solution: dict) -> dict:
    """Per photo: its reprojection residuals, from solution.json."""
    rows: dict = {}
    for r in solution["residuals"]:
        if r["type"] != "reprojection" or not r.get("enabled"):
            continue
        photo, point = r["nodes"]
        rows.setdefault(photo, []).append({**r, "point": point})
    return rows


def _draw(picture: Path, items: list, out: Path, title: str, lines: list[str], *, worst: int = 3,
          zoom: int = 16, half: int = 6, panel: np.ndarray | None = None, shapes: list | None = None) -> None:
    """The slide's picture: a legend on top; the photo with every corner circled by its verdict and its residual
    drawn ``MAGNIFY`` times longer; underneath, the ``worst`` corners zoomed ``zoom`` times (nearest neighbour)
    with the detected pixel (blue x) and the solved graph's projection (green +)."""
    import cv2

    im = cv2.imread(str(picture), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(picture)
    photo = im.copy()
    for poly, colour, closed in shapes or []:
        pts = np.round(np.asarray(poly)).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(photo, [pts], closed, colour, 1, cv2.LINE_AA)
    for it in items:
        (u, v), (pu, pv) = it["px"], it["proj"]
        col = (60, 200, 40) if it["inlier"] else (40, 40, 230)
        end = (u + MAGNIFY * (pu - u), v + MAGNIFY * (pv - v))
        cv2.line(photo, (round(u), round(v)), (round(end[0]), round(end[1])), (0, 170, 255), 2, cv2.LINE_AA)
        cv2.circle(photo, (round(u), round(v)), 6, col, 2, cv2.LINE_AA)
    if panel is not None:
        import cv2 as _cv
        p = _cv.resize(panel, (int(panel.shape[1] * photo.shape[0] / panel.shape[0]), photo.shape[0]))
        photo = np.concatenate([photo, p], axis=1)
    W = photo.shape[1]
    text = [title, *lines,
            f"Circles: detected corners (green inside the 99% gate, red outside); orange: residual x{MAGNIFY:.0f}. "
            f"Zooms x{zoom}: blue x detected, green + solved projection."
            + (" Teal: the resulting model's plates; magenta: a 0.25 m cube on each (a pose check, not evidence)."
               if shapes else "")]
    width = max(40, (W - 16) // 10)  # characters per line at this font
    wrapped = []
    for t in text:
        import textwrap
        wrapped.extend(textwrap.wrap(t, width) or [""])
    legend = np.full((26 * len(wrapped) + 10, W, 3), 255, np.uint8)
    for i, t in enumerate(wrapped):
        cv2.putText(legend, t, (8, 24 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    parts = [legend, photo]
    ranked = sorted(items, key=lambda i: -float(np.linalg.norm(i["whitened"])))[:worst]
    crops = []
    h, w = im.shape[:2]
    for it in ranked:
        cx, cy = (int(round(c)) for c in it["proj"])
        cx, cy = min(max(cx, half), w - half - 1), min(max(cy, half), h - half - 1)
        big = cv2.resize(im[cy - half:cy + half + 1, cx - half:cx + half + 1], None, fx=zoom, fy=zoom,
                         interpolation=cv2.INTER_NEAREST)

        def to(p):
            return tuple(int(round(v)) for v in (np.asarray(p) - [cx - half, cy - half]) * zoom - 0.5)
        cv2.drawMarker(big, to(it["proj"]), (60, 200, 40), cv2.MARKER_CROSS, 40, 3)
        cv2.drawMarker(big, to(it["px"]), (255, 120, 0), cv2.MARKER_TILTED_CROSS, 30, 3)
        err = float(np.linalg.norm(np.asarray(it["proj"]) - np.asarray(it["px"])))
        cv2.putText(big, f"{it['point']}: {err:.2f} px", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 230), 2)
        crops.append(big)
    if crops:
        strip = np.concatenate(crops, axis=1)
        strip = cv2.resize(strip, None, fx=W / strip.shape[1], fy=W / strip.shape[1], interpolation=cv2.INTER_NEAREST)
        parts.append(strip)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.concatenate(parts, axis=0))


def contributions(solution: dict) -> list[dict]:
    """Every kind of evidence and what it contributes, from solution.json's residuals: per factor type (and kind),
    how many factors, their chi-squared and its share of the graph's, the RMS whitened residual of each factor
    (``sqrt(chi2 / dof)``, 1 when a factor agrees as its sigma says), and how many sit outside the 99% gate.
    A regulariser's chi-squared is listed but is never agreement (it is not evidence). Largest share first."""
    by: dict = {}
    for r in solution["residuals"]:
        if not r.get("enabled") or "chi2" not in r:
            continue
        k = (r["type"], r.get("kind") or "measurement")
        e = by.setdefault(k, {"type": k[0], "kind": k[1], "factors": 0, "chi2": 0.0, "dof": 0, "outsideGate": 0,
                              "rms": [], "sources": set()})
        e["factors"] += 1
        e["chi2"] += float(r["chi2"])
        e["dof"] += int(r.get("dof") or len(r.get("whitened") or []) or 1)
        e["rms"].append(float(np.sqrt(r["chi2"] / max(int(r.get("dof") or 1), 1))))
        e["outsideGate"] += int(r.get("outsideGate", 0 if r.get("inlier", True) else 1))
        if r.get("source"):
            e["sources"].add(str(r["source"]))
    total = sum(e["chi2"] for e in by.values())
    out = []
    for e in by.values():
        out.append({**e, "share": e["chi2"] / total if total > 0 else 0.0,
                    "chi2PerDof": e["chi2"] / max(e["dof"], 1), "worstRms": max(e["rms"]),
                    "sources": sorted(e["sources"])[:12]})
    return sorted(out, key=lambda e: -e["chi2"])


def _contributions_picture(rows: list[dict], out: Path, total_chi2: float) -> None:
    """The contributions slide: a legend, then one box per evidence type of its factors' RMS whitened residual
    against the 99% gate for one row (2.58), labelled with its share of the graph's chi-squared."""
    import cv2
    import textwrap
    from tools.factorgraph import plots
    groups = [(f"{e['type']} {100 * e['share']:.0f}%", e["rms"]) for e in rows]
    ctx = {g[0] for g, e in zip(groups, rows) if e["kind"] == "regulariser"}
    W = max(960, 120 * len(groups))
    box = plots.box_plot(groups, title="RMS whitened residual per factor, by type",
                         unit="sigma", limit=float(np.sqrt(CHI2_99_1)), limit_label="99% gate, one row",
                         context=ctx, size=(W, 460))
    lines = [f"Every kind of evidence and what it contributes: solution.json's enabled factors, graph chi2 "
             f"{total_chi2:.1f}. A box is one evidence type's factors; 1 sigma is agreement as its sigma says; "
             f"grey: a regulariser (listed, never agreement)."]
    lines += [f"{e['type']} ({e['kind']}): {e['factors']} factors, chi2 {e['chi2']:.1f} = {100 * e['share']:.1f}%, "
              f"chi2/dof {e['chi2PerDof']:.2f}, worst {e['worstRms']:.2f} sigma, {e['outsideGate']} outside the gate"
              for e in rows]
    wrapped = [w for t in lines for w in (textwrap.wrap(t, max(40, (W - 16) // 10)) or [""])]
    legend = np.full((26 * len(wrapped) + 10, W, 3), 255, np.uint8)
    for i, t in enumerate(wrapped):
        cv2.putText(legend, t, (8, 24 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.concatenate([legend, box], axis=0))


def _sigma_text(s: dict) -> str:
    """The points' 1-sigma, or why there is none (a solve without covariance)."""
    if s["median"] is None:
        return "n/a (the solve has no covariance)"
    return f"median {s['median']:.2f} mm, max {s['max']:.2f} mm"


def review(evidence_path: Path, solution_path: Path, out_dir: Path, *, model_ifc: Path | None = None,
           project_id: str = "P9001", name: str = "Factor graph review", model_in_solve_frame: bool = False) -> dict:
    """Write the review into ``out_dir``: ``deck/`` (a project repository with the presentation) and
    ``slides/*.png`` with ``review.json`` listing every slide, its picture and its figures.

    The deck needs the model and the solve in one frame: an absolute solve (control points), or a model built from
    this solve's own estimates (``model_in_solve_frame``: a reconstruction from photos alone, whose model is drawn
    in the frame the solve chose). Otherwise the solve sits in a local frame the model does not share, an overlay
    would show a misregistration that is not the graph's, and no deck is made (a note slide says why)."""
    # one absolute base: tools/duck joins a relative picture to its evidence_root again
    evidence_path, solution_path, out_dir = Path(evidence_path).resolve(), Path(solution_path), Path(out_dir)
    ev = json.loads(evidence_path.read_text(encoding="utf-8"))
    sol = json.loads(solution_path.read_text(encoding="utf-8"))
    est = sol["estimates"]
    rows = _photo_rows(sol)
    total_chi2 = sum(r["chi2"] for r in sol["residuals"] if r.get("enabled"))
    base = evidence_path.parent
    slides = []
    deck = photos = None
    if model_ifc is not None and not ev.get("control") and not model_in_solve_frame:
        model_ifc = None
        slides.append({"slide": "deck", "kind": "note",
                       "about": "no deck: the evidence has no control points, so the solve is in a local frame "
                                "and the model (project frame) would not register with the photos; a model built "
                                "from this solve's estimates says so (model_in_solve_frame)"})
    if model_ifc is not None:
        from tools.duck import Deck, circle, line, at
        from tools.duck.story import new_repo
        repo = new_repo(out_dir / "deck", project_id=project_id, name=name, ifc=model_ifc)
        deck = Deck(repo, title=name, evidence_root=base, by="factorgraph review")
        photos = deck.layer("evidence-photos", "The photos, through their solved cameras")
    from tools.factorgraph import plots
    from tools.factorgraph import plates as PL
    from tools.factorgraph.graph import CHI2_99
    # marker plates are drawn only for evidence with markers (L0); a reconstruction of anything else has none
    size = float(ev["markers"]["size"]) if ev.get("markers") else None
    plates = PL.fit_plates({k: {kk: np.asarray(vv) for kk, vv in v.items()} for k, v in est.items()}, size) \
        if size else {}
    px_err = {p: [float(np.linalg.norm(r["whitened"])) * r["sigma"] for r in rs] for p, rs in rows.items()}
    sigmas = [r["sigma"] for rs in rows.values() for r in rs]
    gate_px = float(np.sqrt(CHI2_99[2]) * np.median(sigmas)) if sigmas else None
    for ph in ev["photos"]:
        pid = ph["id"]
        if pid not in est:
            slides.append({"slide": pid, "kind": "photo", "placed": False,
                           "about": f"{pid}: not placed by initialization (solution.json has no estimate)"})
            continue
        K = np.asarray(ph["K"])
        R, c = np.asarray(est[pid]["R"]), np.asarray(est[pid]["c"])
        picture = Path(ph["image"]) if Path(ph["image"]).is_absolute() else base / ph["image"]
        from PIL import Image
        with Image.open(picture) as im:
            w, h = im.size
        items = []
        for r in rows.get(pid, []):
            solved = np.asarray(est[r["point"]]["p"], dtype=np.float64)
            uv, z = se3.project_points(K, R, c, solved[None, :])
            # The detected corner as a place: on its pixel's ray, at the solved point's depth (measured marks are 3D).
            world = _lift(K, R, c, r["measurement"], float(z[0]))
            items.append({"point": r["point"], "px": [float(v) for v in r["measurement"]],
                          "proj": uv[0].tolist(), "world": world, "solved": solved.tolist(),
                          "inlier": r["inlier"], "chi2": r["chi2"],
                          "whitened": r["whitened"],
                          "err": float(np.linalg.norm(r["whitened"])) * r["sigma"]})
        chi2 = sum(i["chi2"] for i in items)
        worst = max((float(np.linalg.norm(i["whitened"])) for i in items), default=0.0)
        out_of_gate = sum(1 for i in items if not i["inlier"])
        lines = [f"solution.json: {len(items)} reprojection factors; chi2 {chi2:.1f} = "
                 f"{100 * chi2 / max(total_chi2, 1e-12):.1f}% of the graph's {total_chi2:.1f}",
                 f"largest whitened residual {worst:.2f} sigma; {out_of_gate} outside the 99% gate; "
                 f"lines drawn {MAGNIFY:.0f}x their length"]
        png = out_dir / "slides" / f"{pid}.png"
        shapes = []
        for pl in plates.values():
            top = pl["corners"] + size * pl["R"][:, 2]
            P = np.concatenate([pl["corners"], top])
            uvp, zp = se3.project_points(K, R, c, P)
            if (zp <= 0).any():
                continue
            shapes.append((uvp[:4], (160, 160, 0), True))
            shapes.append((uvp[4:], (200, 0, 200), True))
            for k in range(4):
                shapes.append((np.stack([uvp[k], uvp[4 + k]]), (200, 0, 200), False))
        others = [v for p, vs in px_err.items() if p != pid for v in vs]
        panel = plots.box_plot([(pid, px_err.get(pid, [])), ("other photos", others)],
                               title="Residual per corner", unit="px", limit=gate_px,
                               limit_label="99% gate", context={"other photos"}, size=(360, 480))
        _draw(picture, items, png, f"{pid}: detected corners and the solved graph's residuals", lines, panel=panel,
              shapes=shapes)
        slide = {"slide": pid, "kind": "photo", "picture": str(png), "factors": len(items), "chi2": chi2,
                 "chi2Share": chi2 / max(total_chi2, 1e-12), "worstWhitened": worst, "outsideGate": out_of_gate}
        slides.append(slide)
        if deck is not None:
            cam = _survey_camera(R, c, K, w, h)
            ref = photos.frame(pid, picture, cam, source=str(picture.name))
            plot, traced = residual_figure(items, gate_px)
            shown = _corners_that_fit(items, len(plot))
            notes = []
            for it in shown:
                # In the world: the detected corner, and its residual towards the solved point, MAGNIFY times longer.
                d, s_ = np.asarray(it["world"]), np.asarray(it["solved"])
                end = (d + MAGNIFY * (s_ - d)).tolist()
                if it["point"] not in traced:       # the figure rings its traced corners itself
                    notes.append(circle(world=it["world"], tone="load" if it["inlier"] else "warning"))
                notes.append(line(at(world=it["world"]), at(world=end), tone="warning"))
            notes += plot
            import re
            deck.frame("photo-" + re.sub(r"[^a-z0-9-]+", "-", pid.lower())[:56], f"{pid}: its corners and residuals", about=" ".join(lines)[:400],
                       through=ref, opacity=0.5, notes=notes)
    # The overview: points with their uncertainty, control points with their residuals.
    cov = sol.get("covariance", {})
    pts = {k: v["p"] for k, v in est.items() if "p" in v}
    sig = {k: float(np.sqrt(max(np.max(np.linalg.eigvalsh(np.asarray(cov[k]))), 0.0))) for k in pts if k in cov}
    control = [r for r in sol["residuals"] if r["type"] == "control_prior" and r.get("enabled")]
    over = {"slide": "overview", "kind": "overview", "points": len(pts),
            "pointSigmaMm": {"median": 1000 * float(np.median(list(sig.values()))) if sig else None,
                             "max": 1000 * float(max(sig.values())) if sig else None},
            "control": [{"point": r["id"].split("/", 1)[1], "whitened": r["whitened"], "inlier": r["inlier"]}
                        for r in control],
            "gaugeFixed": sol["settings"].get("gaugeFixed"), "solveVersion": sol["version"],
            "evidenceHash": sol["evidenceHash"]}
    import cv2
    ov_png = out_dir / "slides" / "overview.png"
    ov_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ov_png), plots.box_plot([(p, px_err.get(p, [])) for p in [ph["id"] for ph in ev["photos"]]],
                                            title="Reprojection residual per corner, by photo", unit="px",
                                            limit=gate_px, limit_label="99% gate", size=(960, 420)))
    over["picture"] = str(ov_png)
    slides.append(over)
    contrib = contributions(sol)
    c_png = out_dir / "slides" / "contributions.png"
    _contributions_picture(contrib, c_png, total_chi2)
    slides.append({"slide": "contributions", "kind": "contributions", "picture": str(c_png),
                   "types": [{k: v for k, v in e.items() if k != "rms"} for e in contrib]})
    if deck is not None and pts:
        from tools.duck import look_at, note, circle
        P = np.array(list(pts.values()))
        ctr = P.mean(0)
        notes = [circle(world=list(map(float, p)), tone="load") for p in P[:150]]
        for r in over["control"][:20]:
            notes.append(note(f"{r['point']}: control, whitened {np.linalg.norm(r['whitened']):.2f}",
                              world=list(map(float, pts[r["point"]])), tone="warning"))
        deck.frame("overview", "The solved points and the control points",
                   about=(f"solution.json {sol['version']}: {len(pts)} points, 1-sigma "
                          f"{_sigma_text(over['pointSigmaMm'])}; gauge fixed: {over['gaugeFixed']}.")[:400],
                   camera=look_at((ctr[0] - 1.5, ctr[1] - 2.5, ctr[2] + 2.5), ctr.tolist()), notes=notes)
    if deck is not None and pts and contrib:
        from tools.duck import look_at, note
        P = np.array(list(pts.values()))
        ctr = P.mean(0)
        notes = [note(f"{e['type']}: {e['factors']} factors, {100 * e['share']:.0f}% of chi2, "
                      f"chi2/dof {e['chi2PerDof']:.2f}, {e['outsideGate']} outside the gate",
                      screen=[0.04, 0.08 + 0.06 * i], tone="warning" if e["outsideGate"] else "neutral")
                 for i, e in enumerate(contrib[:12])]
        deck.frame("contributions", "What each kind of evidence contributes",
                   about=(f"solution.json {sol['version']}: chi2 {total_chi2:.1f} over "
                          f"{sum(e['factors'] for e in contrib)} factors of {len(contrib)} types; largest share "
                          f"{contrib[0]['type']} ({100 * contrib[0]['share']:.0f}%).")[:400],
                   camera=look_at((ctr[0] - 1.5, ctr[1] - 2.5, ctr[2] + 2.5), ctr.tolist()), notes=notes)
    written = deck.write() if deck is not None else None
    if written is not None:
        from tools.duck.story import commit
        written["commit"] = commit(out_dir / "deck", f"the review: {name}")   # Datum opens a repository at a commit
    doc = {"magnify": MAGNIFY, "slides": slides, "deck": written}
    (out_dir / "review.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return doc
