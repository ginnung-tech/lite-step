"""The frames a survey leaves behind, told in order: how each picture was tied to the model and what it showed.

``survey_frames`` turns one source of a ``survey/`` folder into the steps Heimdal took with it:

1. the picture alone (the evidence);
2. the points named in it (each pixel circled, with the model point it stands for);
3. every camera that was tried, with why it was kept or refused (the picture half over the model);
4. the camera that was frozen, with each named point's miss drawn from its pixel to where the model has it;
5. what a tool then measured through that camera (the shape overlay with its findings, the traced edges).

A note states only what a record states, in the record's units, and stands where the record places it; the
frame's text names the file. What no record places is left off the frame.

A story script calls it for the sources that matter and adds the frames only that project has.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Sequence

from . import Deck, DuckError, Layer, Survey, at, circle, column_x, labels, line, note, _write_json


#: A project id Datum opens (ginnung-native tools/ginnung_project/refs.py CANONICAL_PROJECT_ID_RE): P0001 and up.
PROJECT_ID_RE = re.compile(r"P(?:000[1-9]|00[1-9][0-9]|0[1-9][0-9]{2}|[1-9][0-9]{3,5})")


def new_repo(path: str | Path, *, project_id: str, name: str, ifc: str | Path, title: Optional[str] = None) -> Path:
    """A project repository in the ``project/`` layout with one model, given as an IFC. Refuses a folder that
    already holds something else, and a project id Datum would not open."""
    if not PROJECT_ID_RE.fullmatch(project_id):
        raise DuckError(f"project id {project_id!r} is not one Datum opens (P0001, P0002, ...)")
    repo = Path(path)
    if repo.exists() and any(p.name not in ("duck", "project") for p in repo.iterdir()) and not (repo / "ginnung.json").is_file():
        raise DuckError(f"{repo} holds something that is not a project")
    (repo / "project/models/main").mkdir(parents=True, exist_ok=True)
    if not (repo / ".git").exists():
        subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "core.autocrlf", "false"], check=True)
    _write_json(repo / "ginnung.json", {"schemaVersion": 1, "projectId": project_id, "name": name, "ifcSchema": "IFC4X3",
                                        "git": {"hub": "local", "upstreams": []}})
    (repo / ".gitattributes").write_text("project/** -text\n", encoding="utf-8")
    target = repo / "project/models/main/model.ifc"
    if not target.is_file() or not target.samefile(ifc):
        shutil.copyfile(ifc, target)
    _write_json(repo / "project/scene.json", {"scene": "1.0", "active": "main", "items": [
        {"id": "main", "kind": "model", "title": title or name, "source": {"kind": "ifc"}}]})
    return repo


def commit(repo: str | Path, message: str) -> Optional[str]:
    """Commit everything in the deck's repository; Datum opens a repository only at a commit. Returns the commit,
    or None when nothing changed. The author is the deck's tool, not whoever runs it."""
    repo = Path(repo)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    if not subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True,
                          check=True).stdout.strip():
        return None
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=lite-step duck", "-c", "user.email=duck@localhost",
                    "commit", "-q", "-m", message], check=True)
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def _frame_base(deck: Deck, source_id: str) -> str:
    """The start of a source's frame ids: its own id in the views' alphabet. Two sources that would read the same
    (``a_b`` and ``a-b``) or one too long for its step's suffix get a few characters of the id's hash."""
    import hashlib
    import re

    base = re.sub(r"[^a-z0-9-]+", "-", source_id.lower()).strip("-") or "source"
    room = 63 - len(deck.prefix) - len("-camera-v999")
    if len(base) > room or f"{deck.prefix}{base}-evidence" in deck.views:
        base = f"{base[:room - 7].rstrip('-')}-{hashlib.sha256(source_id.encode('utf-8')).hexdigest()[:6]}"
    return base


def _sentence(text: str) -> str:
    text = " ".join(str(text).split())
    return text if not text or text[-1] in ".!?" else text + "."


def _short(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def survey_frames(deck: Deck, survey: Survey, source_id: str, *, pictures: Layer, fits: Optional[Layer] = None,
                  shapes: Optional[Layer] = None, inks: Optional[Layer] = None, rounds: Optional[Layer] = None,
                  label: Optional[str] = None, history: bool = True, max_points: int = 14) -> list[str]:
    """The frames of one source. ``pictures`` takes the source's own picture; ``fits``, ``shapes`` and ``inks``
    take the overlays the survey wrote, when given and when the survey has them. Returns the frames' ids."""
    src = survey.sources[source_id]
    what = label or src.get("title") or source_id
    best = survey.best(source_id)
    cam = best["camera"]
    fid = _frame_base(deck, source_id)
    made: list[str] = []
    photo = pictures.frame(source_id, survey.picture(source_id), cam, source=f"survey/{src['file']}")
    drawing = cam["kind"] == "ortho"
    made.append(deck.frame(f"{fid}-evidence", _short(what, 120),
                           about=_short(f"The {'drawing' if drawing else 'photo'} as it came in: {src.get('origin') or src.get('title') or source_id}. "
                                        f"Nothing is fitted yet.", 400),
                           through=photo, opacity=1.0, hide_model=True))
    points = best.get("controlPoints") or []
    if points:
        shown = sorted(points[:max_points], key=lambda p: p["px"][1])
        notes = labels([(_short(f"{p.get('note') or i + 1}: ({p['world'][0]:.1f}, {p['world'][1]:.1f}, {p['world'][2]:.1f}) m", 90),
                         at(world=_on_ray(cam, p["px"], p["world"])), "load") for i, p in enumerate(shown)], x=column_x(cam))
        made.append(deck.frame(f"{fid}-points", f"{len(points)} points tie it to the model",
                               about=_short(f"From survey/cameras.json, camera version {best['version']}: each circle is a pixel named in the "
                                            f"picture; its label is the note and the model point recorded for it (east, north, up, in metres)."
                                            + (f" Named by {points[0]['by']}." if points[0].get("by") else "")
                                            + (f" {len(points) - max_points} more are not drawn." if len(points) > max_points else ""), 400),
                               through=photo, opacity=1.0, hide_model=True, notes=notes))
    versions = survey.versions(source_id)
    if history and fits is not None and len(versions) > 1:
        for v in versions:
            if v is best:
                continue
            overlay = survey.overlay(v)
            if overlay is None:
                continue
            ref = fits.frame(f"{source_id}-v{v['version']}", overlay, v["camera"], source=f"survey/{v['overlay']}")
            verdict = "refused" if v.get("gate") != "passed" else "passed, later replaced"
            made.append(deck.frame(f"{fid}-camera-v{v['version']}", f"Camera {v['version']}: {verdict}",
                                   about=_short(f"survey/cameras.json, gate {v.get('gate')}: {_sentence(v.get('reason', ''))} The picture is the overlay the survey "
                                                f"wrote for this camera ({v['overlay']}).", 400),
                                   through=ref, opacity=0.75))
    notes = []
    if points and cam["kind"] == "perspective":
        for p in points[:max_points]:
            seen = _on_ray(cam, p["px"], p["world"])
            notes.append(circle(world=seen, tone="load"))
            notes.append(line(at(world=seen), at(world=p["world"]), tone="warning"))
    residual = best.get("residualMm")
    fit_words = f"residualMm {residual}. " if isinstance(residual, (int, float)) and residual else ""
    made.append(deck.frame(f"{fid}-camera", f"The camera that was frozen (version {best['version']}, {best.get('gate', 'no gate')})",
                           about=_short(f"survey/cameras.json: {_sentence(best.get('reason', ''))} {fit_words}The picture lies half over the model. "
                                        f"{'Each circle is a named pixel; the line runs to where the model has that point, so its length is the miss.' if notes else ''}", 400),
                           through=photo, opacity=0.5, notes=notes))
    shape = _latest(survey.dir / "shape", source_id)
    if shapes is not None and shape is not None:
        doc = json.loads(shape.read_text(encoding="utf-8"))
        overlay = survey.dir / doc["overlay"]
        if overlay.is_file() and doc.get("cameraVersion") == best["version"]:
            ref = shapes.frame(source_id, overlay, cam, source=f"survey/{doc['overlay']}")
            rel = f"survey/shape/{shape.name}"
            notes, drawn, total = finding_notes(doc, cam)
            contour = doc.get("contour") or {}
            words = f"From {rel}. "
            if contour:
                words += f"Contour distance: mean {contour.get('meanMm')} mm, max {contour.get('maxMm')} mm. "
            words += f"Tolerance {doc.get('toleranceMm')} mm at {(doc.get('mmPerPx') or [None])[0]} mm per pixel. "
            words += (f"Grey: both outlines; blue: the picture's only; red: the model's only. {drawn} of {total} findings drawn, "
                      f"largest error area first; a bar spans model edge to picture edge where the finding is at its most.")
            if doc.get("scaleNote") and len(words) + len(doc["scaleNote"]) + 14 <= 400:
                words += f" Tool's note: {doc['scaleNote']}"
            made.append(deck.frame(f"{fid}-shape", f"Outline against outline: IoU {doc.get('iou')}", about=_short(words, 400),
                                   through=ref, opacity=1.0, hide_model=True, notes=notes))
    ink = survey.dir / "ink" / f"{source_id}.png"
    if inks is not None and ink.is_file():
        ref = inks.frame(source_id, _inked(survey.picture(source_id), ink), cam, source=f"survey/ink/{source_id}.png")
        made.append(deck.frame(f"{fid}-mask", "What was read out of the picture",
                               about="The mask a tool took from the picture, tinted on it with its edge drawn bright: a drawing's ink, or the "
                                     "region a photo was cut into (building against sky). Every outline measurement starts from this edge, "
                                     "so a mask that leaks into a neighbour or the sky is the first thing to correct.",
                               through=ref, opacity=1.0, hide_model=True))
    made.extend(_round_frames(deck, survey, source_id, cam, rounds, fid) if rounds is not None else [])
    return made


def _round_frames(deck: Deck, survey: Survey, source_id: str, cam: dict, rounds: Layer, fid: str) -> list[str]:
    """The latest minion round's overlay of this source (the whole picture, not its crops), in false colour, with
    the elements the round found shifted, each noted where it stands."""
    from PIL import Image

    numbered = sorted((int(p.name), p) for p in (survey.dir / "rounds").glob("*") if p.name.isdigit()) \
        if (survey.dir / "rounds").is_dir() else []
    listed = survey.dir / "shots.json"
    crops = {s["id"]: s["cropPx"] for s in json.loads(listed.read_text(encoding="utf-8")).get("shots", [])
             if s.get("cropPx")} if listed.is_file() else {}
    for n, folder in reversed(numbered):
        for shot_file in sorted((folder / "shots").glob("*.json")) if (folder / "shots").is_dir() else ():
            shot = json.loads(shot_file.read_text(encoding="utf-8"))
            overlay = folder / "overlays" / f"{shot_file.stem}.webp"
            if shot.get("source") != source_id or not overlay.is_file():
                continue
            # The round saw through the camera it names, which a later fit may have replaced.
            cam = next((v["camera"] for v in survey.versions(source_id) if v["version"] == shot.get("cameraVersion")), cam)
            # Only a shot of the whole picture: a crop's pixels are not the camera's. The survey's shot list says
            # what was cropped; without it the overlay's shape is all there is to go by.
            crop = crops.get(shot.get("shot") or shot_file.stem)
            w, h = float(cam["imageW"]), float(cam["imageH"])
            with Image.open(overlay) as im:
                whole = abs(im.width / im.height - w / h) <= 0.01
            if crop is not None:
                whole = whole and crop[0] <= 1 and crop[1] <= 1 and crop[2] >= w - 1 and crop[3] >= h - 1
            if not whole:
                continue
            ref = rounds.frame(source_id, overlay, cam, source=f"survey/rounds/{n}/overlays/{overlay.name}")
            notes = []
            groups = sorted((g for g in shot.get("groups") or [] if g.get("shiftWorldMm") and g.get("worldMin")),
                            key=lambda g: -g.get("pixels", 0))[:5]
            for g in groups:
                mid = [(g["worldMin"][i] + g["worldMax"][i]) / 2 for i in range(3)]
                east, north, up = g["shiftWorldMm"]
                moves = ", ".join(f"{abs(v):g} mm {pos if v > 0 else neg}" for v, pos, neg in
                                  ((east, "east", "west"), (north, "north", "south"), (up, "up", "down")) if v)
                if not moves:
                    continue
                name = str(g.get("element", "")).split(":")[1] if ":" in str(g.get("element", "")) else str(g.get("element", ""))
                notes.append((_short(f"{name}: lines land on ink if moved {moves}; support {g.get('support')} as built, "
                                     f"{g.get('supportShifted')} moved", 110), at(world=mid), "warning", -mid[2]))
            notes = labels([n[:3] for n in sorted(notes, key=lambda n: n[3])], x=column_x(cam))
            made = deck.frame(f"{fid}-round", f"Minion round {n}: F1 {shot.get('f1')}",
                              about=_short(f"From survey/rounds/{n}/shots/{shot_file.name}: precision {shot.get('precision')}, recall "
                                           f"{shot.get('recall')}. Green: the model's lines on the picture's; red: the model's only; blue: the "
                                           f"picture's only. Each note is one of the record's groups: its shiftWorldMm and support, standing at "
                                           f"the middle of the element's box. The {len(groups)} with most pixels are shown.", 400),
                              through=ref, opacity=1.0, hide_model=True, notes=notes)
            return [made]
    return []


def _mm(v) -> str:
    return f"{abs(float(v)):.0f} mm"


def _band_y(band: dict, cam: dict) -> Optional[float]:
    """The middle row of a band, of the part of it that is in the picture: the tool's last band may run past the
    picture's bottom. None for a band wholly outside."""
    top, bottom = float(band["rowsPx"][0]), min(float(band["rowsPx"][1]), float(cam["imageH"]))
    return (top + bottom) / 2 if 0 <= top < bottom else None


def finding_notes(doc: dict, cam: dict, *, most: int = 6) -> tuple[list[dict], int, int]:
    """The notes of a shape record's findings, and how many of how many are drawn. Nothing here is estimated:
    the words are the finding's own fields in the record's units, and each finding stands where the record's
    bands put it. A side finding (falls short, sticks out) is drawn in the band whose edge distance is the
    finding's ``maxMm``, as a bar from the model's edge column to the picture's; an area finding (missing, extra)
    at the middle of the columns its middle band recorded. A finding the bands cannot place is not drawn."""
    bands = doc.get("bands") or []
    side_index = {name: i for i, name in enumerate(((doc.get("sides") or {}).get("left"), (doc.get("sides") or {}).get("right"))) if name}
    findings = doc.get("findings") or []
    ranked = sorted(findings, key=lambda f: -float(f.get("errorM2") or 0))
    items, bars = [], []
    for f in ranked:
        if len(items) >= most:
            break
        rows = f.get("rowsPx")
        if not rows:
            continue
        inside = [b for b in bands if b.get("rowsPx") and b["rowsPx"][0] >= rows[0] and b["rowsPx"][1] <= rows[1]]
        kind = str(f.get("kind", "")).replace("_", " ")
        head = f"{kind}, {f['side']}, rows {rows[0]}-{rows[1]}" if f.get("side") else f"{kind}, rows {rows[0]}-{rows[1]}"
        if f.get("maxMm") is not None and f.get("meanMm") is not None:
            want = [side_index[f["side"]]] if f.get("side") in side_index else [0, 1]
            hit = next(((b, i) for b in inside for i in want
                        if b.get("outMm") and b.get("picture") and b.get("model") and abs(b["outMm"][i] - f["maxMm"]) < 1.0), None)
            if hit is None:
                continue
            b, i = hit
            y = _band_y(b, cam)
            if y is None:
                continue
            bars.append(line(at(px=(b["model"][i], y)), at(px=(b["picture"][i], y)), tone="load"))
            items.append((f"{head}: mean {_mm(f['meanMm'])}, at most {_mm(f['maxMm'])} (bar: rows {b['rowsPx'][0]}-{b['rowsPx'][1]})",
                          at(px=(b["picture"][i], y)), "warning"))
        elif f.get("areaM2") is not None:
            key = "picture" if f.get("kind") == "missing" else "model"
            placed = [b for b in inside if b.get(key)]
            if not placed:
                continue
            placed = [b for b in placed if _band_y(b, cam) is not None]
            if not placed:
                continue
            b = placed[len(placed) // 2]
            y = _band_y(b, cam)
            items.append((f"{head}: {f['areaM2']} m2 in the {key} only", at(px=((b[key][0] + b[key][1]) / 2, y)), "warning"))
    items.sort(key=lambda t: t[1]["px"][1])
    return bars + labels(items, x=column_x(cam), ring=False), len(items), len(findings)


def _on_ray(cam: dict, px: Sequence[float], world: Sequence[float]) -> list[float]:
    """A named pixel as a place: the point on its pixel's ray (the picture's camera) nearest the model point
    recorded for it. Measured marks stand in 3D; the line from here to ``world`` is the miss."""
    import numpy as np
    from tools.survey.camera import OrthoCamera, camera_from_contract, basis
    c = camera_from_contract(cam)
    w = np.asarray(world, dtype=np.float64)
    if isinstance(c, OrthoCamera):
        _, _, fwd = basis(c.direction, c.up)
        return c.to_world([px], float(w @ fwd))[0].tolist()
    o, d = c.ray([px])
    return (o + float((w - o) @ d[0]) * d[0]).tolist()


def _inked(photo: Path, ink: Path):
    """The ink mask (any value above zero is ink) drawn bright on its photo, dimmed."""
    from PIL import Image, ImageChops, ImageFilter

    with Image.open(photo) as p, Image.open(ink) as m:
        base = p.convert("RGB")
        mask = m.convert("L").point(lambda v: 255 if v else 0).resize(base.size, Image.NEAREST)
        tint = Image.blend(base, Image.new("RGB", base.size, (90, 235, 255)), 0.4)
        base = Image.composite(tint, base.point(lambda v: v * 0.6), mask)
        k = 3 if max(base.size) < 1400 else 5
        edge = ImageChops.difference(mask.filter(ImageFilter.MaxFilter(k)), mask.filter(ImageFilter.MinFilter(k)))
        base.paste(Image.new("RGB", base.size, (90, 235, 255)), (0, 0), edge)
        return base


def _latest(folder: Path, source_id: str) -> Optional[Path]:
    best, best_v = None, -1
    for p in folder.glob(f"{source_id}-v*.json") if folder.is_dir() else ():
        try:
            v = int(p.stem.rsplit("-v", 1)[1])
        except ValueError:
            continue
        if v > best_v:
            best, best_v = p, v
    return best


def camera_ring(deck: Deck, survey: Survey, sources: Sequence[str], *, eye: Sequence[float], target: Sequence[float],
                frame_id: str = "cameras", title: str = "Where each picture was taken from") -> str:
    """One frame from above: a note at every frozen camera's position."""
    from . import look_at

    notes = []
    for sid in sources:
        cam = survey.best(sid)["camera"]
        if cam["kind"] == "perspective":
            notes.append(note(sid, world=cam["viewPoint"]))
            notes.append(circle(world=cam["viewPoint"], tone="load"))
            notes.append(line(at(world=cam["viewPoint"]), at(world=list(target)), tone="load"))
    return deck.frame(frame_id, title,
                      about="Every circle is a camera the survey froze, in the model's own coordinates. Together they say which sides of the building the evidence covers.",
                      camera=look_at(eye, target, origin_offset=deck.origin_offset), notes=notes)
