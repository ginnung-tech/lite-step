"""What a survey round leaves to be seen in Datum, and what it takes away (contracts `layers` 1.5, `survey` 1.7).

A round makes hundreds of pictures and computed assets, almost all temporary (INTERFACES.md E, "Many assets per
round"). They live in the round's folder, `survey/rounds/<n>/`, and go with it:

- `forget_earlier_rounds`: `survey inspect` for round n deletes `rounds/<m>/` for every m < n before it runs, so
  the commit that adds round n removes the earlier ones. The latest round stays for Heimdal's next run and Datum.
- `finding_scenes`: one evidence scene per consensus shift, `rounds/<n>/evidence/r<n>-<element>/scene.json`
  (evidence 1.1, `round: n`, `source.kind: "survey"`): the element's box, the displacement as a measurement from
  where the model has it to where the sources put it, and the sources' pictures as frames where their cameras are
  perspective. Datum lists it with its round and drops it when the folder goes.

What matters from a round lives on in its BCF comment and in git history.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

ROUND_FOLDER = re.compile(r"[1-9]\d*")
_SLUG = re.compile(r"[^a-z0-9]+")


def forget_earlier_rounds(rounds_dir: Path, n: int) -> list[int]:
    """Delete `rounds_dir/<m>/` for every whole-number m < n; any other folder is left alone. Returns the rounds
    deleted, in order."""
    gone: list[int] = []
    if not rounds_dir.is_dir():
        return gone
    for d in sorted(rounds_dir.iterdir(), key=lambda p: (not ROUND_FOLDER.fullmatch(p.name), p.name)):
        if d.is_dir() and ROUND_FOLDER.fullmatch(d.name) and int(d.name) < n:
            shutil.rmtree(d)
            gone.append(int(d.name))
    if gone:
        logger.info("[survey.rounds] round %d: deleted the earlier rounds' folders %s (survey 1.7: a round lives "
                    "until the next)", n, gone)
    return sorted(gone)


def scene_id(n: int, element: str, taken: set[str]) -> str:
    """`r<n>-<element as a slug>`, at most 63 characters, unique among `taken` (a number is added)."""
    base = f"r{n}-" + (_SLUG.sub("-", element.lower()).strip("-") or "element")
    base = base[:63].rstrip("-")
    out, k = base, 2
    while out in taken:
        tail = f"-{k}"
        out = base[:63 - len(tail)].rstrip("-") + tail
        k += 1
    taken.add(out)
    return out


def _boxes(reports: Sequence[dict]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each measured element's world box, the union over the shots that measured it."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for r in reports:
        for g in r.get("groups", []):
            if "worldMin" not in g or "worldMax" not in g:
                continue
            lo, hi = np.asarray(g["worldMin"], float), np.asarray(g["worldMax"], float)
            if g["element"] in out:
                a, b = out[g["element"]]
                lo, hi = np.minimum(a, lo), np.maximum(b, hi)
            out[g["element"]] = (lo, hi)
    return out


def _perspective_sources(workdir: Path) -> set[str]:
    """Sources whose latest passed camera is perspective: the ones a scene can show as frames."""
    from .layers import _inside

    path = _inside(Path(workdir), "survey/cameras.json")  # never outside the working directory
    if not path.exists():
        return set()
    latest: dict[str, dict] = {}
    for cam in json.loads(path.read_text(encoding="utf-8"))["cameras"]:
        if cam.get("gate") == "passed" and (cam["source"] not in latest or cam["version"] > latest[cam["source"]]["version"]):
            latest[cam["source"]] = cam
    return {s for s, c in latest.items() if c["camera"].get("kind") == "perspective"}


def _frames(workdir: Path, out: Path, shown: list[str], n: int, sid: str) -> bool:
    """The shown sources' pictures as the scene's frames; False (said) when there are none or they fail."""
    from .layers import LayerError, frames_from_survey

    if not shown:
        return False
    try:
        frames_from_survey(workdir, out, shown)
        return True
    except (LayerError, OSError, KeyError) as e:
        logger.warning("[survey.rounds] round %d, %s: frames left out (%s)", n, sid, e)
        return False


def finding_scenes(workdir: Path, out_dir: Path, n: int, found: dict, reports: Sequence[dict], *, tol_m: float,
                   model_commit: Optional[str] = None) -> list[str]:
    """Write one evidence scene per consensus shift under `out_dir/evidence/` and return their ids. Nothing is
    written, and the reason is logged, when the model's commit is unknown (a scene names what it measured)."""
    from .layers import SCENE_MAX_FRAMES, LayerError, _head_commit, view_onto, write_scene

    shifts = found.get("shifts", [])
    if not shifts:
        return []
    commit = model_commit or _head_commit(workdir)
    if commit is None:
        logger.warning("[survey.rounds] round %d: %d finding(s) without an evidence scene: the working directory "
                       "has no git commit to name (layers: a scene names the model commit it was measured on)",
                       n, len(shifts))
        return []
    boxes = _boxes(reports)
    pictures = _perspective_sources(workdir)
    identity = {"scale": 1.0, "rotation": np.eye(3).tolist(), "translation": [0.0, 0.0, 0.0], "to": "ifc", "units": "m"}
    taken: set[str] = set()
    written: list[str] = []
    for f in shifts:
        element = f["element"]
        if element not in boxes:
            logger.warning("[survey.rounds] round %d: no box for %s (no shot measured its extent); no scene", n, element)
            continue
        lo, hi = boxes[element]
        d = np.asarray(f["displacementMm"], float)
        size = float(np.linalg.norm(d))
        centre = (lo + hi) / 2.0
        sid = scene_id(n, element, taken)
        out = out_dir / "evidence" / sid
        shown = [s for s in f.get("seenBy", f.get("sources", [])) if s in pictures][:SCENE_MAX_FRAMES]
        frames = _frames(workdir, out, shown, n, sid)
        dx, dy, dz = (int(round(v)) for v in d)
        unknown = f.get("unknownAxes") or []
        claim = {
            "text": f"{element} is {size:,.0f} mm from where the pictures put it ({dx}, {dy}, {dz} mm; "
                    f"{f['consensus'].replace('_', ' ')})" + (", along an axis no picture sees: unknown" if unknown else ""),
            "refs": [element], "valueMm": round(size, 1), "toleranceMm": round(tol_m * 1000.0, 1),
            "method": f"displacement solved across {f.get('measured', 0)} shot(s) of {len(f.get('sources', []))} "
                      f"source(s), residual {f.get('residualMm', 0)} mm",
            "from": {"tool": "survey inspect", "round": n, "finding": f"shift:{element}"},
        }
        label = f"pictures {size:,.0f} mm · model 0 mm · {size:,.0f} mm"
        measurement = {"id": "m1", "from": centre.round(4).tolist(), "to": (centre + d / 1000.0).round(4).tolist(),
                       "evidenceMm": round(size, 1), "modelMm": 0.0, "differenceMm": round(size, 1), "label": label}
        box = {"min": (np.minimum(lo, centre + d / 1000.0) - 0.25).round(4).tolist(),
               "max": (np.maximum(hi, centre + d / 1000.0) + 0.25).round(4).tolist()}
        try:
            write_scene(out, scene_id=sid, title=f"Round {n}: {element}", claim=claim,
                        source={"kind": "survey", "layer": None}, model_commit=commit, transform=identity,
                        alignment={"method": "identity", "gate": {"passed": True, "rmsMm": 0.0, "limitMm": 100.0},
                                   "points": []},
                        box=box, view=view_onto(box), measurements=[measurement], frames=frames, round_n=n)
        except (LayerError, OSError) as e:
            logger.warning("[survey.rounds] round %d, %s: no scene (%s)", n, sid, e)
            shutil.rmtree(out, ignore_errors=True)
            continue
        written.append(sid)
    logger.info("[survey.rounds] round %d: %d evidence scene(s) of %d finding(s)", n, len(written), len(shifts))
    return written
