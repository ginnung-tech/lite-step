"""The factor test harness's command line (README "Commands"). Run it by path, from the repository root:

    python tools/factortest/cli.py render --level L0
    python tools/factortest/cli.py run --level L0 --capture C1 --evidence E5 --noise T0 --seeds 0
    python tools/factortest/cli.py suite --level L0 [--write-baseline]
    python tools/factortest/cli.py review <run folder>
    python tools/factortest/cli.py render --level L1 --variant church --capture C1 --seeds 0
    python tools/factortest/cli.py handoff --level L1 --variant church --capture C1 --seed next --out <folder>
    python tools/factortest/cli.py shadow-check --level L4 --variant textured --seed 4
    python tools/factortest/cli.py shadow-check --set <a kept truth set>
    python tools/factortest/cli.py agent-suite --level L1 --seeds 4 --models qwen/qwen4-35b-a3b --runs 5 --ref HEAD
    python tools/factortest/cli.py agent-check [--models a,b]
    python tools/factortest/cli.py agent-timings tools/factortest/runs/agent/<suite>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.factortest import run as RUN  # noqa: E402
from tools.factortest import render as R  # noqa: E402
from tools.factortest import scene as S  # noqa: E402


def _list(value: str | None, default: list) -> list:
    return default if not value else [v.strip() for v in value.split(",") if v.strip()]


def _seeds(value: str | None, default: list) -> list[int]:
    if not value:
        return list(default)
    out = []
    for part in value.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    dup = sorted({s for s in out if out.count(s) > 1})
    if dup:
        raise SystemExit(f"--seeds {value}: seed {dup} given twice; a run counted twice narrows the NEES bounds")
    return out


def _table(summary: dict) -> str:
    rows = ["| group | runs | camera RMSE mm | rotation deg | point p50 mm | point p95 mm | checkpoint mm | NEES per point "
            "| joint NEES / dof (95% bounds) | coverage |", "|---|---|---|---|---|---|---|---|---|---|"]

    def f(m, k, scale=1000.0):
        v = m.get(k)
        return "n/a" if v is None else f"{v['median'] * scale:.2f}"
    for g, row in summary["groups"].items():
        m, n = row["metrics"], row["nees"]
        nees = "n/a | n/a" if n is None else (f"{n['mean']:.2f} | {n['jointPerDof']:.2f} "
                                              f"({n['jointBounds95'][0]:.2f}-{n['jointBounds95'][1]:.2f})")
        cov = "n/a" if n is None else f"{n['coverage95'] * 100:.0f}%"
        rows.append(f"| {g} | {row['runs']} | {f(m, 'cameraPositionRmseM')} | {f(m, 'cameraRotationMeanDeg', 1)} | "
                    f"{f(m, 'pointErrorMedianM')} | {f(m, 'pointErrorP95M')} | {f(m, 'checkpointErrorM')} | {nees} | "
                    f"{cov} |")
    return "\n".join(rows)


def _plots(runs: list[dict], path: Path) -> None:
    """The suite's errors as vertical box plots: one panel per metric (its own axis), one box per group, each
    box the spread over seeds."""
    import cv2
    import numpy as np

    from tools.factorgraph import plots
    groups = sorted({f"{r['capture']}/{r['evidence']}/{r['noise']}" for r in runs})

    def vals(key, scale, g):
        return [r["metrics"][key] * scale for r in runs if "metrics" in r and r["metrics"].get(key) is not None
                and f"{r['capture']}/{r['evidence']}/{r['noise']}" == g]

    def nees(g):
        return [r["metrics"]["jointNees"]["value"] / r["metrics"]["jointNees"]["dof"] for r in runs
                if "metrics" in r and r["metrics"].get("jointNees")
                and f"{r['capture']}/{r['evidence']}/{r['noise']}" == g]
    size = (max(480, 70 * len(groups) + 90), 360)
    panels = [
        plots.box_plot([(g, vals("cameraPositionRmseM", 1000, g)) for g in groups],
                       title="Camera position RMSE", unit="mm", size=size),
        plots.box_plot([(g, vals("pointErrorMedianM", 1000, g)) for g in groups],
                       title="Point error, median per run", unit="mm", size=size),
        plots.box_plot([(g, vals("checkpointErrorM", 1000, g)) for g in groups if "/E5/" in g],
                       title="Checkpoint error (E5)", unit="mm", size=size),
        plots.box_plot([(g, nees(g)) for g in groups if "/E5/" in g], title="Joint NEES per dof, per run (E5)",
                       unit="", limit=1.0, limit_label="honest = 1", size=size),
    ]
    row1, row2 = np.concatenate(panels[:2], axis=1), np.concatenate(panels[2:], axis=1)
    cv2.imwrite(str(path), np.concatenate([row1, row2], axis=0))


def _review(run_dir: Path) -> int:
    """Review one run: slides from its evidence and solution, the deck over the test scene's model."""
    import subprocess

    from tools.factorgraph import review as RV

    rec = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if "error" in rec:
        print(f"{rec['runId']} failed, nothing to review: {rec['error']}")
        return 1
    model_ifc = None
    # The deck shows the resulting model: the plates fitted to the solved markers (run.py), so what the graph made
    # is what the photos are laid over. Only when it did not compile, the scene's own true model stands in.
    made = (rec.get("resultingModel") or {}).get("ifc")
    script = S.SCENES / f"{rec['level']}_model.py"
    if made and (run_dir / made).is_file():
        model_ifc = run_dir / made
        print(f"model: the resulting model, {rec['resultingModel']['plates']} plates ({made})")
    elif script.is_file():
        print(f"model: the resulting model did not compile; the deck shows the true {rec['level']} model instead")
        build = R.CACHE.parent / "models" / rec["level"]
        build.mkdir(parents=True, exist_ok=True)
        target = build / "output.ifc"
        if not target.is_file() or target.stat().st_mtime < script.stat().st_mtime:
            # compile_main writes beside its script: compile a copy in the cache, never in scenes/
            import os
            import shutil
            copy = build / "model.py"
            shutil.copyfile(script, copy)
            env = {**os.environ, "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
            proc = subprocess.run([sys.executable, str(copy)], cwd=build, capture_output=True, text=True, env=env)
            if proc.returncode != 0 or not target.is_file():
                print(f"the model of {rec['level']} did not compile (the deck is skipped; the slides are not):\n"
                      f"{proc.stderr[-2000:]}")
            else:
                model_ifc = target
        else:
            model_ifc = target
    doc = RV.review(run_dir / "evidence.json", run_dir / "solution.json", run_dir / "review", model_ifc=model_ifc,
                    name=f"{rec['runId']}: the factor graph's evidence")
    for sl in doc["slides"]:
        if sl["kind"] == "note":
            print(sl["about"])
        elif sl["kind"] == "photo" and sl.get("picture"):
            print(f"{sl['slide']}: {sl['factors']} factors, chi2 share {sl['chi2Share']:.1%}, worst "
                  f"{sl['worstWhitened']:.2f} sigma, {sl['outsideGate']} outside the gate -> {sl['picture']}")
        elif sl["kind"] == "photo":
            print(sl["about"])
    o = doc["slides"][-1]
    print(f"overview: {o['points']} points, 1-sigma {RV._sigma_text(o['pointSigmaMm'])}; control {len(o['control'])}")
    print(f"deck: {doc['deck']}" if doc["deck"] else "deck: skipped (no model)")
    print(f"review written to {run_dir / 'review'}")
    return 0


def _conventions_check(spec: dict, set_dir: Path) -> dict:
    """The projection check's conventions part for a scene without markers (L1): Godot's own
    ``unproject_position`` of every true corner against the harness's projection with the exported K and pose,
    and every corner inside every photo. The rendered part measures marker corners; L1 has none."""
    import numpy as np

    from tools.factorgraph import se3
    from tools.factortest import projection as PC
    rs = R.load_set(set_dir)
    seed = json.loads((set_dir / "scene.json").read_text(encoding="utf-8"))["seed"]
    truth = S.scene_truth(spec, 1.0, seed)
    P = np.stack([truth[k] for k in rs["checkPoints"]])
    errs, inside = [], True
    w, h = spec["image"]["width"], spec["image"]["height"]
    for cam in rs["cameras"]:
        uv, z = se3.project_points(cam["K"], cam["R_project_cam"], cam["centre"], P)
        g = np.asarray(cam["checkPixelsGodot"], dtype=float)
        errs.extend(np.linalg.norm(uv - g, axis=1).tolist())
        inside &= bool((z > 0).all() and (uv[:, 0] >= 0).all() and (uv[:, 0] <= w).all()
                       and (uv[:, 1] >= 0).all() and (uv[:, 1] <= h).all())
    worst = max(errs)
    return {"pass": worst <= PC.LIMIT_PX and inside, "conventionsMaxPx": worst, "corners": len(P),
            "photos": len(rs["cameras"]), "allInside": inside}


def truth_root(given: Path | None = None) -> Path:
    """Where the truth behind every handoff is kept: ``infrastructure/factortest-truth`` beside this repository
    (or beside its worktree folder), else ``given``."""
    if given is not None:
        root = Path(given).resolve()
        if not (root / "README.md").is_file():
            raise SystemExit(f"{root}: not a truth folder (it has no README.md with the table of sets)")
        return root
    for base in (ROOT.parent, ROOT.parent.parent):
        root = base / "infrastructure" / "factortest-truth"
        if (root / "README.md").is_file():
            return root
    raise SystemExit("no infrastructure/factortest-truth beside this repository: give --truth-root")


def resolve_seed(spec: dict, value: str, root: Path, calibration: bool) -> int:
    """``--seed``: a number, or ``next`` (the lowest blind seed no kept truth set of the scene has used). A blind
    handoff never takes a calibration seed (0 to 2) unless ``--calibration`` says it is one."""
    if value == "next":
        if calibration:
            raise SystemExit("--seed next picks a blind seed; give a calibration seed by number")
        return S.next_blind_seed(spec, root)
    try:
        seed = int(value)
    except ValueError:
        raise SystemExit(f"--seed {value!r}: a number or next") from None
    if (seed in S.CALIBRATION_SEEDS) != calibration:
        raise SystemExit(f"--seed {seed}: seeds {list(S.CALIBRATION_SEEDS)} are kept for calibration, and a blind "
                         "run takes 3 and up" + (" (--calibration is for those seeds only)" if calibration else
                                                  "; say --calibration to hand over a calibration seed"))
    if not calibration and seed in S.blind_seeds_used(root, spec["level"]):
        raise SystemExit(f"--seed {seed}: {spec['level']} seed {seed} was handed over before (see {root / 'README.md'}); "
                         "a blind run takes photos no run has seen (--seed next)")
    return seed


def set_name(spec: dict, capture: str, seed: int) -> str:
    return "-".join([spec["level"], *([spec["variant"]] if spec.get("variant") else []), capture, f"s{seed}"])


def keep_truth(spec: dict, capture: str, seed: int, d: Path, root: Path, *, handoff: Path, tier: str = "T0") -> Path:
    """Copy the render set's truth to ``root/<set name>/`` (``renders/``, ``cameras.json``, ``cameras.godot.json``,
    ``scene.json``, ``job.json`` and the meshes), with ``noise.json`` (the tier the handoff's photos were given: an
    agent run applies the same one to the clean renders), and add its row to ``root/README.md``. Refuses a set
    already kept."""
    import shutil

    name = set_name(spec, capture, seed)
    dst = root / name
    if dst.exists():
        raise SystemExit(f"{dst} is kept already: a truth set is never overwritten")
    (dst / "renders").mkdir(parents=True)
    rs = json.loads((d / "cameras.json").read_text(encoding="utf-8"))
    for c in rs["cameras"]:
        shutil.copyfile(d / c["image"], dst / "renders" / c["image"])
    for f in ("cameras.json", "cameras.godot.json", "scene.json", "job.json"):
        shutil.copyfile(d / f, dst / f)
    for f in sorted(d.glob("*.glb")):
        shutil.copyfile(f, dst / f.name)
    from tools.factortest import noise as N
    (dst / "noise.json").write_text(json.dumps({"tier": tier, "version": N.version(spec)}) + "\n",
                                    encoding="utf-8", newline="\n")
    code = RUN.code_version()
    commit = code["commit"][:7] + (" (tools/ changed)" if code["dirty"] else "")
    row = (f"| {name} | `{spec['level']}.json` | {spec.get('variant') or '(none)'} | {capture} | {seed} | `{commit}` | "
           f"Datum, `stage.render` on {R.datum_port()}; noise {tier} |")
    readme = root / "README.md"
    text = readme.read_text(encoding="utf-8")
    lines = text.splitlines()
    last = max(i for i, ln in enumerate(lines) if ln.startswith("| ") and not ln.startswith("| ---"))
    lines.insert(last + 1, row)
    readme.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"truth kept: {dst} (handoff {handoff}); row added to {readme}")
    return dst


def write_handoff(spec: dict, cameras: list[dict], seed: int, photos: dict[str, Path], out: Path) -> tuple[dict, list]:
    """The handoff's photos (``photos``: each camera's image name to the picture to hand over) under neutral names,
    and its ``evidence.json``, written into ``out``; returns the evidence and what it states besides the photos.
    Used by ``handoff`` (a fresh render) and by the agent runs (``agent/``: a kept truth set's renders)."""
    import shutil

    import numpy as np

    (out / "photos").mkdir(parents=True)
    ev_photos = []
    for i, c in enumerate(cameras):
        src = Path(photos[c["image"]])
        name = f"photo-{i + 1:02d}{src.suffix}"
        shutil.copyfile(src, out / "photos" / name)
        ev_photos.append({"id": f"photo-{i + 1:02d}", "image": f"photos/{name}", "K": np.asarray(c["K"]).tolist(),
                          "distortion": None, "size": c["size"]})
    truth = S.scene_truth(spec, 1.0, seed)
    ev = {
        "about": spec["handoff"]["about"] + " Pixels and K count from the picture's top-left corner (the top-left pixel's centre is (0.5, 0.5)); no lens "
                 "distortion. Nothing else is known: no camera poses, no GPS, no survey.",
        "photos": ev_photos,
    }
    said = []
    if "tape" in spec:
        t = spec["tape"]
        true_len = float(np.linalg.norm(truth[t["between"][0]] - truth[t["between"][1]]))
        measured = true_len + float(np.random.default_rng([30_000, seed]).normal(0.0, t["sigma"]))
        ev["tape"] = {"what": t["what"], "lengthM": round(measured, 4), "sigmaM": t["sigma"]}
        said.append(f"tape {measured:.4f} m")
    if "scaleFigure" in spec:
        ev["figure"] = {**S.figure_drawing(spec), "sigmaM": spec["scaleFigure"].get("sigma", 0.002),
                        "note": "made to these sizes; sigmaM is the maker's tolerance on each"}
        said.append("figure '1'")
    if "time" in spec["sun"]:
        h = spec["handoff"]
        g = spec["geo"]
        ev["where"] = {"latitude": g["latitude"], "longitude": g["longitude"], "sigmaDeg": h.get("geoSigmaDeg", 0.001),
                       "note": "from the phone, for the whole walk"}
        ev["when"] = {"time": spec["sun"]["time"], "sigmaS": h.get("clockSigmaS", 60),
                      "note": "the phone's clock, for the whole walk; the sky was clear"}
        said.append(f"place and time {spec['sun']['time']}")
    ev["frame"] = ("Build the model in a right-handed frame with Z up, metres; put its origin and heading where you "
                   "like and say where. If you can tell where north is, give the compass bearing of your +Y.")
    (out / "evidence.json").write_text(json.dumps(ev, indent=1), encoding="utf-8")
    return ev, said


def _handoff(spec: dict, capture: str, seed: int, tier: str, out: Path, root: Path | None = None) -> int:
    """One render set as a person would hand it over (E1): the photos under neutral names, each with its K; the
    tape (one measurement with its sigma) when the scene has one; the figure's drawing when one stands there; the
    place and the time the photos were taken (the sun's, with the clock's and the place's own sigmas), never the
    heading. No poses, no truth: those are kept in ``root`` (``keep_truth``), never in the handoff."""
    from tools.factortest import noise as N
    if not S.has_boxes(spec):
        raise SystemExit("handoff is built for scenes of solids (L1 on)")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    if root is not None and (root / set_name(spec, capture, seed)).exists():
        raise SystemExit(f"{root / set_name(spec, capture, seed)} is kept already: a truth set is never overwritten")
    d = R.render(spec, capture, seed)
    pc = _conventions_check(spec, d)
    if not pc["pass"]:
        raise SystemExit(f"the render set fails its conventions check: {pc}")
    rs = R.load_set(d)
    photos = N.apply(tier, spec, d, [c["image"] for c in rs["cameras"]], seed,
                     d / "noise" / f"{tier}-s{seed}-{N.version(spec)}")
    ev, said = write_handoff(spec, rs["cameras"], seed, {c["image"]: Path(photos[c["image"]]) for c in rs["cameras"]},
                             out)
    print(f"handoff: {len(ev['photos'])} photos, {', '.join(said) or 'nothing else'} -> {out}")
    if root is not None:
        keep_truth(spec, capture, seed, d, root, handoff=out, tier=tier)
    else:
        print(f"(the truth stays in the render cache only: {d})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="factortest", description="The factor test harness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("render", "run", "suite"):
        p = sub.add_parser(name)
        p.add_argument("--level", required=True, help="test scene, e.g. L0")
        p.add_argument("--capture", help="comma list, e.g. C1,C2 (default: the scene's)")
        p.add_argument("--seeds", help="e.g. 0-9 or 0,3 (default: the scene's)")
        if name != "render":
            p.add_argument("--evidence", help="comma list, e.g. E1,E2,E5 (default: the scene's)")
            p.add_argument("--noise", help="comma list, e.g. T0,T1 (default: the scene's)")
        if name == "render":
            p.add_argument("--force", action="store_true", help="render again even when cached")
        if name == "suite":
            p.add_argument("--write-baseline", action="store_true",
                           help="write baselines/<level>.json from this suite (only after a reviewed change)")
        p.add_argument("--variant", help="the scene's variant, e.g. L1's church (default: its first)")
    ho = sub.add_parser("handoff", help="the evidence of one render set as a person would hand it over, no truth")
    ho.add_argument("--level", required=True)
    ho.add_argument("--variant")
    ho.add_argument("--capture", required=True)
    ho.add_argument("--seed", required=True, help="a blind seed (3 and up) or next: the lowest no kept truth set "
                    "of the scene has used")
    ho.add_argument("--calibration", action="store_true", help="hand over a calibration seed (0 to 2)")
    ho.add_argument("--noise", default="T0", help="T0, T1 or T2 (T1 through a known lens)")
    ho.add_argument("--out", type=Path, required=True, help="a new folder")
    ho.add_argument("--truth-root", type=Path, help="where the truth is kept (default: infrastructure/"
                    "factortest-truth beside this repository)")
    sc = sub.add_parser("shadow-check", help="does the rendered shadow fall where the scene's sun puts it? (L3)")
    sc.add_argument("--set", type=Path, help="a kept truth set (scene.json, cameras.json, job.json, renders) "
                    "instead of --level")
    sc.add_argument("--level")
    sc.add_argument("--variant")
    sc.add_argument("--capture", default="C1")
    sc.add_argument("--seed", type=int, default=0)
    rv = sub.add_parser("review", help="the rubber-ducky review of one run")
    rv.add_argument("run_dir", type=Path)
    so = sub.add_parser("score", help="a run's result (factortest-result 1.0) against the truth, any level")
    so.add_argument("--without-tape", action="store_true", help="withhold the tape from the handoff and score")
    so.add_argument("--truth", type=Path, required=True, help="the render set (scene.json, cameras.json)")
    so.add_argument("--result", type=Path, required=True, help="the run's result.json")
    so.add_argument("--ifc", type=Path, help="the run's resulting model: the tube's surface both ways")
    so.add_argument("--traces", type=Path, help="the run's traces (default: traces/ beside the result)")
    so.add_argument("--out", type=Path, help="write the score here (JSON)")
    ag = sub.add_parser("agent-suite", help="weak models on blind seeds, each in its own container (README \"Agent runs\")")
    ag.add_argument("--level", required=True, help="L1, L3, L4 or L5")
    ag.add_argument("--without-tape", action="store_true", help="withhold the tape from the handoff and score")
    ag.add_argument("--seeds", required=True, help="blind seeds (3 and up), e.g. 4 or 3-7; each needs a kept truth set")
    ag.add_argument("--models", required=True, help="comma list of agent/models.json ids")
    ag.add_argument("--runs", type=int, default=1, help="runs per model and seed")
    ag.add_argument("--ref", default="HEAD", help="the Lite-STEP commit the agents get (a blind copy of it)")
    ag.add_argument("--compare", help="an earlier suite of the same level, by its name under runs/ (a path is read as its last part): each metric paired per seed, with a bootstrap interval")
    ag.add_argument("--budget", type=float, default=10.0, help="the suite's dollars, at most 10")
    ag.add_argument("--run-budget", type=float, default=1.0, help="each run's dollars")
    ag.add_argument("--run-minutes", type=float, default=45.0, help="each run's wall clock")
    ag.add_argument("--image", default="ah-run:latest", help="the run image (agent/image/build.sh)")
    ag.add_argument("--gl", choices=("d3d12", "llvmpipe"), default="d3d12", help="Datum on the GPU (WSL) or not")
    ag.add_argument("--truth-root", type=Path, help="where the truth is kept (default: infrastructure/"
                    "factortest-truth beside this repository)")
    ac = sub.add_parser("agent-check", help="does each model answer a tool call and a picture through pi?")
    ac.add_argument("--models", help="comma list (default: every model in agent/models.json)")
    ac.add_argument("--image", default="ah-run:latest")
    ac.add_argument("--gl", choices=("d3d12", "llvmpipe"), default="d3d12")
    at = sub.add_parser("agent-timings", help="recompute where each run's time went, into run.json and the summary")
    at.add_argument("suite_dir", type=Path, nargs="+", help="tools/factortest/runs/agent/<suite>")
    ap_args = ap.parse_args(argv)
    if ap_args.cmd == "agent-timings":
        from tools.factortest.agent import suite as AS
        for d in ap_args.suite_dir:
            AS.retime(d)
            print((d / "summary.md").read_text(encoding="utf-8"))
        return 0
    if ap_args.cmd == "agent-suite":
        from tools.factortest.agent import suite as AS
        AS.run_suite(level=ap_args.level, seeds=_seeds(ap_args.seeds, []), models=_list(ap_args.models, []),
                     runs=ap_args.runs, ref=ap_args.ref, image=ap_args.image, suite_budget=ap_args.budget,
                     run_budget=ap_args.run_budget, run_minutes=ap_args.run_minutes,
                     truth_root=truth_root(ap_args.truth_root), compare=ap_args.compare, gl=ap_args.gl,
                     without_tape=ap_args.without_tape)
        return 0
    if ap_args.cmd == "agent-check":
        from tools.factortest.agent import check as AC
        from tools.factortest.agent import plan as AP
        from tools.factortest.agent import suite as AS
        r = AC.check(_list(ap_args.models, list(AP.load_models())), image=ap_args.image, out_root=AS.RUNS,
                     gl=ap_args.gl)
        return 0 if all(v["pass"] for v in r.values()) else 1
    if ap_args.cmd == "review":
        return _review(ap_args.run_dir)
    if ap_args.cmd == "score":
        from tools.factortest import score as SC
        try:
            r = SC.score(ap_args.truth, ap_args.result, ap_args.ifc, traces=ap_args.traces,
                         without_tape=ap_args.without_tape)
        except SC.ResultError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        text = json.dumps(r, indent=1)
        if ap_args.out:
            SC.out_file(ap_args.out).write_text(text, encoding="utf-8")
        print(text)
        return 0
    if ap_args.cmd == "shadow-check" and ap_args.set is not None:
        from tools.factortest import shadow_check as SC
        r = SC.check(None, ap_args.set)
        print(json.dumps({k: v for k, v in r.items() if k != "edgeProfile"}, indent=1))
        return 0 if r["pass"] else 1
    if not ap_args.level:
        raise SystemExit("--level is required (or --set for shadow-check)")
    spec = S.load(ap_args.level, ap_args.variant)
    if ap_args.cmd == "shadow-check":
        from tools.factortest import shadow_check as SC
        r = SC.check(spec, R.render(spec, ap_args.capture, ap_args.seed))
        print(json.dumps({k: v for k, v in r.items() if k != "edgeProfile"}, indent=1))
        return 0 if r["pass"] else 1
    if ap_args.cmd == "handoff":
        root = truth_root(ap_args.truth_root)
        seed = resolve_seed(spec, ap_args.seed, root, ap_args.calibration)
        print(f"{spec['level']} seed {seed}")
        return _handoff(spec, ap_args.capture, seed, ap_args.noise, ap_args.out, root)
    caps = _list(ap_args.capture, spec["captures"])
    seeds = _seeds(ap_args.seeds, spec["seeds"])
    if ap_args.cmd == "render":
        bad = 0
        for c in caps:
            for s in seeds:
                d = R.render(spec, c, s, force=ap_args.force)
                if S.has_boxes(spec):
                    pc = _conventions_check(spec, d)
                    bad += not pc["pass"]
                    print(f"{c} seed {s}: conventions check {'pass' if pc['pass'] else 'FAIL'} (max "
                          f"{pc['conventionsMaxPx']:.1e} px over {pc['corners']} corners in {pc['photos']} photos; "
                          f"every corner inside every photo: {pc['allInside']}) -> {d}")
                    continue
                pc = RUN.projection_check(spec, d)
                bad += not pc["pass"]
                print(f"{c} seed {s}: projection check {'pass' if pc['pass'] else 'FAIL'} "
                      f"(conventions {pc['conventionsMaxPx']:.1e} px, rendered max {pc['renderedMaxPx']:.3f} px, "
                      f"median {pc['renderedMedianPx']:.3f} px, {pc['cornersMeasured']} corners measured"
                      + (f"; nothing measurable in {', '.join(pc['photosUnmeasured'])}" if pc["photosUnmeasured"] else "")
                      + ")")
        return 1 if bad else 0
    if S.has_boxes(spec):
        raise SystemExit(f"{spec['level']}: runs and suites are not built yet (the factor graph's front-end "
                         "detects markers only); render and handoff are")
    mixes = _list(ap_args.evidence, spec["evidence"])
    tiers = _list(ap_args.noise, spec["noise"])
    stamp = time.strftime("%Y%m%dT%H%M%S")
    root = RUN.RUNS / f"{spec['level']}-{stamp}"
    runs = [RUN.run_one(spec, c, e, t, s, root) for c in caps for e in mixes for t in tiers for s in seeds]
    if ap_args.cmd == "run":
        for r in runs:
            print(json.dumps({k: r.get(k) for k in ("runId", "metrics", "error")}, indent=1))
        print(f"runs written to {root}")
        return 1 if any("error" in r for r in runs) else 0
    baseline = RUN.load_baseline(spec["level"])
    summary = RUN.summarize(spec, runs, baseline)
    summary["runsDir"] = str(root)
    summary["code"] = RUN.code_version()
    (root / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    md = _table(summary)
    (root / "summary.md").write_text(md + "\n", encoding="utf-8")
    _plots(runs, root / "summary.png")
    print(md)
    print(f"plots: {root / 'summary.png'}")
    for f in summary["failures"]:
        print(f"FAIL {f['group']}: {f['what']}" + (f" {json.dumps(f.get('detail'))}" if f.get("detail") else ""))
    if baseline is None:
        print(f"no baseline for {spec['level']} yet (baselines/{spec['level']}.json)")
    if ap_args.write_baseline:
        print(f"baseline written: {RUN.write_baseline(spec, summary)}")
    print(f"{spec['level']}: {'PASS' if summary['pass'] else 'FAIL'} ({len(runs)} runs; {root})")
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
