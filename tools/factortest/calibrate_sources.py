"""Calibrate a source of pixel evidence (a person's or an agent's lines) against the truth of render sets.

Every line of the source (a stretch of a ``trace.json``, contract survey-trace 2.0) is compared with the true outline
of the photo it was drawn on, exactly as ``calibrate_snap.py`` does for the snap: the true outline is the tube's
silhouette through the true cameras (``Tube.silhouette``), each line point's error is its signed distance to that
outline along the outline's normal (positive outside the body). Per source and per kind of edge (the stretch's own
``kind``) it writes ``tools.survey.sources.line_statistics``: bias, the spread of whole lines, the scatter about a
line, the correlation length, the outlier share. A line whose median lies more than ``FAR_PX`` from the outline was
drawn on something else (a person's line round another object); it is left out and listed.

    python tools/factortest/calibrate_sources.py <render set> [...] --lines <folder> [--out FILE] [--by MODEL]

``--lines``: a folder of trace files (any depth). A trace's ``photo`` is a camera id of a render set
(``C1-s0-03``), or, with one render set, ``photo-NN``: the set's NN-th camera (a handoff names its photos so).
Calibrate on seeds kept for calibration (0 to 2), never on a test's seed.

The result is merged into ``tools/survey/source_calibration.json`` (``--out``): each source measured gets
``status: measured`` (``provisional`` with fewer than ``MIN_LINES`` lines), its figures per kind, ``from`` (the
render sets) and, for the agent, ``by`` (the model the lines came from, ``--by`` or the stretches' own ``by``; take
the second-best model in use, not the best). A kind with too few lines keeps its old figures. The file is checked
as it is loaded before it is written. These figures are the tools' defaults; the agent may set its own (spec D4).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.factortest import calibrate_snap as CS  # noqa: E402
from tools.survey import sources as S  # noqa: E402
from tools.survey import trace as T  # noqa: E402

FAR_PX = 20.0
MIN_LINES = 20
MIN_LINES_PER_KIND = 3


def truth(render_sets: list[Path]) -> dict:
    """Per camera id: the true outline's visible pixels and outward normals."""
    out = {}
    for rs in render_sets:
        scene = json.loads((rs / "scene.json").read_text(encoding="utf-8"))
        cams = json.loads((rs / "cameras.json").read_text(encoding="utf-8"))["cameras"]
        tube = CS.truth_tube(scene)
        for n, cam in enumerate(cams, 1):
            K = np.asarray(cam["K"], float)
            R = np.asarray(cam["R_project_cam"], float).T
            C = np.asarray(cam["centre"], float)
            sil = tube.silhouette(K, R, C, image_size=tuple(cam["size"]))
            vis = np.asarray(sil["visible"], bool)
            out[cam["id"]] = {"px": np.asarray(sil["px"], float)[vis], "normal": np.asarray(sil["normal"], float)[vis],
                              "set": rs.name, "number": n}
    return out


def camera_for(photo: str, cams: dict, sets: int) -> str:
    if photo in cams:
        return photo
    m = re.fullmatch(r"photo-(\d+)", photo)
    if m and sets == 1:
        by_number = {c["number"]: k for k, c in cams.items()}
        if int(m.group(1)) in by_number:
            return by_number[int(m.group(1))]
    raise SystemExit(f"trace for {photo!r}: no camera of that id in the render sets"
                     + ("" if sets == 1 else " (photo-NN is read only with one render set)"))


def errors(points: np.ndarray, t: dict) -> np.ndarray:
    """Each point's signed distance to the true outline along its normal (+ outside the body)."""
    from scipy.spatial import cKDTree
    _, j = cKDTree(t["px"]).query(points)
    return np.einsum("ij,ij->i", points - t["px"][j], t["normal"][j])


def measure(render_sets: list[Path], lines_dir: Path) -> dict:
    """Per source, per kind: the lines' figures; and the lines left out."""
    cams = truth(render_sets)
    files = sorted(p for p in Path(lines_dir).rglob("*.json"))
    per: dict = {}
    far, used, models = [], 0, set()
    for f in files:
        try:
            raw = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(raw, dict) or "parts" not in raw:
            continue
        tr = T.read(raw)
        t = cams[camera_for(tr["photo"], cams, len(render_sets))]
        used += 1
        for part in tr["parts"]:
            for st in part["stretches"]:
                if st["kind"] == "unsure":
                    continue
                q = T._resample(np.asarray(st["points"], float), T.STEP_PX, False)
                if len(q) < 2:
                    continue
                e = errors(q, t)
                if abs(float(np.median(e))) > FAR_PX:
                    far.append({"file": str(f), "stretch": st["id"], "medianPx": round(float(np.median(e)), 1)})
                    continue
                if st.get("by"):
                    models.add(st["by"])
                per.setdefault(st["source"], {}).setdefault(st["kind"], []).append((q, e))
    if not used:
        raise SystemExit(f"no trace files under {lines_dir}")
    out = {src: {k: S.line_statistics(v) for k, v in kinds.items()} for src, kinds in per.items()}
    return {"sources": out, "far": far, "files": used, "models": sorted(models),
            "from": [rs.name for rs in render_sets]}


def merge(doc: dict, measured: dict, by: str | None) -> dict:
    """``measured`` written into a source calibration document (see the module's docstring)."""
    doc = json.loads(json.dumps(doc))
    for src, kinds in measured["sources"].items():
        entry = doc["sources"][src]
        n_lines = sum(k.get("lines", 0) for k in kinds.values())
        for kind, st in kinds.items():
            if kind not in S.MEASURED_KINDS or st.get("lines", 0) < MIN_LINES_PER_KIND:
                continue
            fields = {k: st[k] for k in S.FIELDS if st.get(k) is not None}
            entry["kinds"].setdefault(kind, {}).update(fields)
        entry["status"] = "measured" if n_lines >= MIN_LINES else "provisional"
        entry["from"] = measured["from"]
        entry["basis"] = (f"{n_lines} lines of {src} traces against the true outline of {', '.join(measured['from'])} "
                          "(tools/factortest/calibrate_sources.py)")
        if src == "agent":
            entry["by"] = by or (measured["models"][0] if len(measured["models"]) == 1 else None)
    return doc


def render_set(path: Path) -> Path:
    p = Path(path).resolve()
    if not (p.is_dir() and (p / "scene.json").is_file() and (p / "cameras.json").is_file()):
        raise SystemExit(f"not a render set (a folder with scene.json and cameras.json): {p}")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sets", nargs="+", type=Path)
    ap.add_argument("--lines", required=True, type=Path, help="a folder of trace.json files")
    ap.add_argument("--out", type=Path, default=S.CALIBRATION)
    ap.add_argument("--by", help="the model the agent's lines came from (else the stretches' own 'by')")
    a = ap.parse_args(argv)
    if not a.lines.is_dir():
        raise SystemExit(f"--lines is a folder of trace files: {a.lines}")
    measured = measure([render_set(p) for p in a.sets], a.lines)
    out = Path(a.out).resolve()
    if out.suffix.lower() != ".json" or not out.parent.is_dir() or out.is_dir():
        raise SystemExit(f"the calibration goes to a .json file in an existing folder: {out}")
    base = json.loads((out if out.is_file() else S.CALIBRATION).read_text(encoding="utf-8"))
    doc = merge(base, measured, a.by)
    try:
        S.check(doc)
    except ValueError as e:
        raise SystemExit(f"not written: {e}") from e
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"sources": {s: {k: {f: v.get(f) for f in S.FIELDS} for k, v in kinds.items()}
                                  for s, kinds in measured["sources"].items()},
                      "far": measured["far"], "files": measured["files"], "written": str(out)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
