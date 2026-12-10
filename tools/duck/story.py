"""The frames a survey leaves behind, told in order: how each picture was tied to the model and what it showed.

``survey_frames`` turns one source of a ``survey/`` folder into the steps Heimdal took with it:

1. the picture alone (the evidence);
2. the points named in it (each pixel circled, with the model point it stands for);
3. every camera that was tried, with why it was kept or refused (the picture half over the model);
4. the camera that was frozen, with each named point's miss drawn from its pixel to where the model has it;
5. what a tool then measured through that camera (the shape overlay with its findings, the traced edges).

A story script calls it for the sources that matter and adds the frames only that project has.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Sequence

from . import Deck, DuckError, Layer, Survey, at, circle, column_x, labels, line, note, _write_json


def new_repo(path: str | Path, *, project_id: str, name: str, ifc: str | Path, title: Optional[str] = None) -> Path:
    """A project repository in the ``project/`` layout with one model, given as an IFC. Refuses a folder that
    already holds something else."""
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
                         at(px=p["px"]), "load") for i, p in enumerate(shown)], x=column_x(cam))
        made.append(deck.frame(f"{fid}-points", f"{len(points)} points tie it to the model",
                               about=_short(f"Each circle is a pixel named in the picture; its label is the model point it stands for "
                                            f"(east, north, up, in metres). Named by {points[0].get('by', 'heimdal')}. "
                                            f"A wrong label here is the usual cause of a camera that will not fit.", 400),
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
                                   about=_short(f"{v.get('reason', '')} Red is the model's outline through this camera, drawn on the picture.", 400),
                                   through=ref, opacity=0.75))
    notes = []
    if points and cam["kind"] == "perspective":
        for p in points[:max_points]:
            notes.append(circle(px=p["px"], tone="load"))
            notes.append(line(at(px=p["px"]), at(world=p["world"]), tone="warning"))
    residual = best.get("residualMm")
    fit_words = f"Residual {residual / 1000:.2f} m over its points. " if isinstance(residual, (int, float)) and residual else ""
    made.append(deck.frame(f"{fid}-camera", f"The camera that was frozen (version {best['version']}, {best.get('gate', 'no gate')})",
                           about=_short(f"{best.get('reason', '')} {fit_words}The picture lies half over the model. "
                                        f"{'Each circle is a named pixel; the line runs to where the model has that point, so its length is the miss.' if notes else ''}", 400),
                           through=photo, opacity=0.5, notes=notes))
    shape = _latest(survey.dir / "shape", source_id)
    if shapes is not None and shape is not None:
        doc = json.loads(shape.read_text(encoding="utf-8"))
        overlay = survey.dir / doc["overlay"]
        if overlay.is_file() and doc.get("cameraVersion") == best["version"]:
            ref = shapes.frame(source_id, overlay, cam, source=f"survey/{doc['overlay']}")
            found = []
            sides = sorted({str(f.get("side", "")) for f in doc.get("findings") or []})
            measured = [f for f in doc.get("findings") or [] if f.get("meanMm") and f.get("rowsPx")]
            for f in sorted(measured, key=lambda f: -abs(f["meanMm"]))[:6]:
                rows = f.get("rowsPx") or [0, 0]
                x = _coloured_x(overlay, cam, rows, right=sides.index(str(f.get("side", ""))) > 0)
                found.append((_short(f"{f.get('kind', '').replace('_', ' ')} {abs(f.get('meanMm', 0)) / 1000:.1f} m mean, "
                                     f"{abs(f.get('maxMm', 0)) / 1000:.1f} m at most, {f.get('side', '')}", 90),
                              at(px=(x, (rows[0] + rows[1]) / 2)), "warning"))
            found.sort(key=lambda t: t[1]["px"][1])
            notes = labels(found, x=column_x(cam), ring=False)
            made.append(deck.frame(f"{fid}-shape", f"Outline against outline: {doc.get('iou', 0) * 100:.0f}% overlap",
                                   about=_short(f"False colour: grey is where the model and the building in the picture agree, blue where the picture has "
                                                f"building and the model has none, red the reverse. Tolerance {doc.get('toleranceMm', 0) / 1000:.1f} m "
                                                f"at {doc.get('mmPerPx', [0])[0] / 1000:.2f} m per pixel.", 400),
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
                east, north, up = (v / 1000 for v in g["shiftWorldMm"])
                moves = ", ".join(f"{abs(v):.1f} m {pos if v > 0 else neg}" for v, pos, neg in
                                  ((east, "east", "west"), (north, "north", "south"), (up, "up", "down")) if abs(v) >= 0.05)
                if not moves:
                    continue
                name = str(g.get("element", "")).split(":")[1] if ":" in str(g.get("element", "")) else str(g.get("element", ""))
                notes.append((_short(f"{name}: picture has it {moves} ({g.get('support', 0) * 100:.0f}% agree as built, "
                                     f"{g.get('supportShifted', 0) * 100:.0f}% if moved)", 90), at(world=mid), "warning", -mid[2]))
            notes = labels([n[:3] for n in sorted(notes, key=lambda n: n[3])], x=column_x(cam))
            made = deck.frame(f"{fid}-round", f"Minion round {n}: {shot.get('f1', 0) * 100:.0f}% of the lines agree",
                              about=_short(f"False colour through the frozen camera: green where the model's lines lie on the picture's, red where "
                                           f"only the model has a line, blue where only the picture has. Precision {shot.get('precision', 0) * 100:.0f}%, "
                                           f"recall {shot.get('recall', 0) * 100:.0f}%. The notes are the elements the round would move.", 400),
                              through=ref, opacity=1.0, hide_model=True, notes=notes)
            return [made]
    return []


def _coloured_x(overlay: Path, cam: dict, rows: Sequence[float], *, right: bool) -> float:
    """The column, in the camera's pixels, where a false-colour overlay is red or blue within ``rows``, on the left
    or the right half of what is coloured there: where a finding of that side stands."""
    import numpy as np
    from PIL import Image

    w, h = int(cam["imageW"]), int(cam["imageH"])
    with Image.open(overlay) as im:
        a = np.asarray(im.convert("RGB").resize((w, h), Image.NEAREST)).astype(int)
    band = a[max(0, int(rows[0])):max(int(rows[0]) + 1, int(rows[1]))]
    r, g, b = band[..., 0], band[..., 1], band[..., 2]
    cols = np.nonzero(((r - np.maximum(g, b) > 70) | (b - np.maximum(r, g) > 50)).any(axis=0))[0]
    if cols.size == 0:
        return w * (0.65 if right else 0.35)
    mid = (cols.min() + cols.max()) / 2
    half = cols[cols >= mid] if right else cols[cols <= mid]
    return float(np.median(half if half.size else cols))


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
