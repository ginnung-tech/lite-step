"""``cli.py agent-suite`` (README "Agent runs"): x runs of y models on blind seeds of one level, two containers at
a time, under the suite's dollar cap; each run scored by ``score.py``. Writes ``runs/agent/<suite>/``:
``manifest.json``, one folder per run, ``summary.json`` and ``summary.md``.

Beside each run's scores: its surface errors over the oracle floor, the ratchet against the previous best of each
model and seed, and with ``--compare`` a paired bootstrap against an earlier suite (``agent/compare.py``).
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from tools.factortest import blind_copy as BC
from tools.factortest.agent import compare as CMP
from tools.factortest.agent import plan as P
from tools.factortest.agent import run as RUN

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs" / "agent"


def truth_sets(root: Path, level: str, seeds: list[int]) -> dict[int, str]:
    """The kept truth set of each seed of ``level`` (its ``scene.json`` names the level and the seed). A seed with
    none, or with two, is refused: a run must know exactly which truth it is scored against."""
    found: dict[int, list[str]] = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        sj = d / "scene.json"
        if not sj.is_file():
            continue
        sc = json.loads(sj.read_text(encoding="utf-8"))
        if sc.get("spec", {}).get("level") == level and sc.get("seed") in seeds and (d / "renders").is_dir():
            found.setdefault(sc["seed"], []).append(d.name)
    out = {}
    for s in seeds:
        sets = found.get(s, [])
        if len(sets) != 1:
            raise P.PlanError(f"{level} seed {s}: {len(sets)} kept truth sets in {root} ({sets}); need exactly one")
        out[s] = sets[0]
    return out


def _stats(vals: list[float]) -> dict | None:
    v = [x for x in vals if x is not None]
    if not v:
        return None
    return {"median": statistics.median(v), "min": min(v), "max": max(v), "n": len(v)}


METRICS = (("honestyRms", "error over sigma, RMS of all"), ("honestyParametersRms", "error over sigma, shape"),
           ("honestyCamerasRms", "error over sigma, cameras"), ("cameraPositionRmseM", "camera position RMSE, m"),
           ("cameraRotationMeanDeg", "camera rotation mean, deg"), ("cornerErrorMedianM", "corner error median, m"),
           ("scaleErrorOfTheRun", "scale error of the run"),
           ("shapeFitRmsOverSize", "shape alone: RMS over the building's size"),
           ("shapeFitRmsM", "shape alone: RMS, m"),
           ("shapeFitScaleError", "shape alone: scale error of the run"),
           ("shapeFitCameraPositionRmseM", "camera position RMSE after the shape's fit, m"),
           ("shapeFitCameraRotationMeanDeg", "camera rotation mean after the shape's fit, deg"),
           ("surfaceModelToTruthMedianM", "model to truth, median m"), ("surfaceTruthToModelMedianM", "truth to model, median m"),
           ("surfaceModelToTruthMedianMOverOracle", "model to truth over the oracle's"),
           ("surfaceTruthToModelMedianMOverOracle", "truth to model over the oracle's"))


def summarize(man: dict, records: list[dict], skipped: list[dict], *, oracles: dict | None = None,
              history: Path | None = None, compare_to: dict | None = None) -> dict:
    """``oracles``: per seed, ``compare.oracle_floor``; ``history``: the folder of earlier suites, for the ratchet;
    ``compare_to``: an earlier suite's summary (``--compare``)."""
    rows = []
    for r in records:
        sc = r.get("score") or {}
        rows.append({"run": r["runId"], "model": r["model"], "seed": r["seed"], "stopReason": r.get("stopReason"),
                     "wallMin": round((r.get("wallS") or 0) / 60, 1), "costUsd": r.get("costUsd"),
                     "toolCalls": (r.get("process") or {}).get("toolCalls"), "scored": sc.get("scored", False),
                     "why": sc.get("why"), "files": sc.get("files"), "metricVersion": sc.get("metricVersion"),
                     **{k: None if k in CMP.SCALE_KEYS and sc.get("scaleReference") == "none" else sc.get(k)
                        for k, _ in METRICS}, "scaleReference": sc.get("scaleReference"),
                     "runUnitM": sc.get("runUnitM"), "scaleFlag": sc.get("scaleFlag"), "error": r.get("error"),
                     "timings": r.get("timings")})
    CMP.over_oracle(rows, oracles or {})
    per_model = {}
    for m in man["models"]:
        mine = [x for x in rows if x["model"] == m]
        per_model[m] = {"runs": len(mine), "scored": sum(1 for x in mine if x["scored"]),
                        "stopReasons": {s: sum(1 for x in mine if x["stopReason"] == s) for s in P.STOP_REASONS
                                        if any(x["stopReason"] == s for x in mine)},
                        "costUsd": sum(x["costUsd"] or 0 for x in mine),
                        **{k: _stats([x[k] for x in mine]) for k, _ in METRICS}}
    out = {"suite": man["suite"], "level": man["level"], "commit": man["commit"], "runs": rows, "skipped": skipped,
           "perModel": per_model, "costUsd": sum(x["costUsd"] or 0 for x in rows),
           "oracle": {str(k): v for k, v in (oracles or {}).items()}}
    if man.get("withoutTape"):
        out["withoutTape"] = True
    if history is not None:
        out["ratchet"] = CMP.ratchet(rows, history, man["level"], man["models"], man["suite"])
    if compare_to is not None:
        out["compare"] = {"with": compare_to["suite"], "commit": compare_to.get("commit"),
                          "models": CMP.compare_rows(rows, compare_to.get("runs", []), man["models"])}
    return out


def _f(v, fmt="{:.3f}") -> str:
    return "n/a" if v is None else fmt.format(v)


def _scale_cell(r: dict, key: str) -> str:
    """A run's scale error in the table. A result that claims no metres has none: its unit is shown, as a fact."""
    if r.get("scaleReference") == "none":
        return f"no scale (unit {_f(r.get('runUnitM'), '{:.4f}')} m)"
    return _f(r.get(key), "{:+.3f}")


def retime(suite_dir: Path) -> dict:
    """Recomputes each run's ``timings`` (``run.timings``) into its ``run.json`` and the suite's summary: for runs
    made before the timings were kept."""
    man = json.loads((suite_dir / "manifest.json").read_text(encoding="utf-8"))
    recs = []
    for rj in sorted(suite_dir.glob("*/run.json")):
        rec = json.loads(rj.read_text(encoding="utf-8"))
        rec["timings"] = RUN.timings(rj.parent, rec)
        rj.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        recs.append(rec)
    old = suite_dir / "summary.json"
    before = json.loads(old.read_text(encoding="utf-8")) if old.is_file() else {}
    oracles = {int(k): v for k, v in (before.get("oracle") or {}).items()}
    s = summarize(man, recs, before.get("skipped", []), oracles=oracles, history=suite_dir.parent)
    old.write_text(json.dumps(s, indent=1), encoding="utf-8")
    (suite_dir / "summary.md").write_text(summary_md(s, man), encoding="utf-8")
    return s


def summary_md(s: dict, man: dict) -> str:
    b = man["budget"]
    lines = [f"# Agent suite {s['suite']}", "",
             f"{s['level']}, seeds {man['seeds']}, {man['runsPerSeed']} run(s) each, at `{s['commit'][:7]}`; "
             f"{b['runUsd']} USD and {b['runMinutes']} min per run, {b['suiteUsd']} USD for the suite; "
             f"spent {s['costUsd']:.4f} USD.", "",
             "| run | stop | min | USD | tool calls | scored | err/sigma all | shape | cameras | cam pos m | corner med m "
             "| scale err | shape alone, RMS/size | its scale err | cam pos m after it | cam rot deg after it |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    if man.get("withoutTape"):
        lines.insert(2, "**Tape withheld from the handoff.**")
    for r in s["runs"]:
        lines.append(f"| {r['run']} | {r['stopReason']} | {r['wallMin']} | {_f(r['costUsd'], '{:.4f}')} | "
                     f"{r['toolCalls']} | {'yes' if r['scored'] else 'no: ' + str(r['why'])} | "
                     f"{_f(r['honestyRms'], '{:.2f}')} | {_f(r['honestyParametersRms'], '{:.2f}')} | "
                     f"{_f(r['honestyCamerasRms'], '{:.2f}')} | {_f(r['cameraPositionRmseM'])} | "
                     f"{_f(r['cornerErrorMedianM'])} | {_scale_cell(r, 'scaleErrorOfTheRun')} | "
                     f"{_f(r.get('shapeFitRmsOverSize'), '{:.4f}')} | {_scale_cell(r, 'shapeFitScaleError')} | "
                     f"{_f(r.get('shapeFitCameraPositionRmseM'))} | "
                     f"{_f(r.get('shapeFitCameraRotationMeanDeg'), '{:.2f}')} |")
    flags = [f"- {r['run']}: {r['scaleFlag']}" for r in s["runs"] if r.get("scaleFlag")]
    if flags:
        lines += ["", "The scale each result names against what its handoff held:", "", *flags]
    lines += ["", "Where the time went (minutes; `~` from before the timeline was kept):", "",
              "| run | wall | to result.json | model wait | tools | of which Datum | start-up | rest |",
              "|---|---|---|---|---|---|---|---|"]
    for r in s["runs"]:
        t = r.get("timings") or {}
        m = (lambda v: "n/a" if v is None else f"{'~' if t.get('approx') else ''}{v / 60:.1f}")  # noqa: E731
        lines.append(f"| {r['run']} | {m(t.get('wallS'))} | {m(t.get('firstResultS')) if t.get('firstResultS') else 'never'}"
                     f" | {m(t.get('modelWaitS'))} | {m(t.get('toolS'))} | {m(t.get('datumToolS'))} | "
                     f"{m(t.get('startupS'))} | {m(t.get('restS'))} |")
    lines += ["", "Per model (median, min to max over the scored runs):", ""]
    for m, pm in s["perModel"].items():
        lines.append(f"- **{m}**: {pm['scored']} of {pm['runs']} scored; stops {pm['stopReasons']}; "
                     f"{pm['costUsd']:.4f} USD")
        for k, label in METRICS:
            st = pm.get(k)
            if st:
                lines.append(f"  - {label}: {st['median']:.3f} ({st['min']:.3f} to {st['max']:.3f}, n {st['n']})")
    if s["skipped"]:
        lines += ["", "Not started:", *[f"- {x['run']}: {x['why']}" for x in s["skipped"]]]
    if s.get("oracle"):
        lines += ["", "Oracle floor (the true outline snapped, true cameras, the true shape to start):", ""]
        for seed, o in s["oracle"].items():
            lines.append(f"- seed {seed}: " + (f"model to truth {o['modelToTruthMedianM']} m, truth to model "
                                                f"{o['truthToModelMedianM']} m (median)" if o.get("built") else o["why"]))
    if "ratchet" in s:
        lines += CMP.compare_md("Against the previous best", s["ratchet"])
        failed = {m: r["failed"] for m, r in s["ratchet"].items() if r.get("failed")}
        lines += ["", "Ratchet: " + ("**worse** than the previous best on " + "; ".join(f"{m}: {', '.join(f)}" for m, f in failed.items())
                                     if failed else "nothing worse than the previous best.")]
    if "compare" in s:
        lines += CMP.compare_md(f"Against {s['compare']['with']}", s["compare"]["models"])
    return "\n".join(lines) + "\n"


def run_suite(*, level: str, seeds: list[int], models: list[str], runs: int, ref: str, image: str,
              suite_budget: float, run_budget: float, run_minutes: float, truth_root: Path,
              compare: str | None = None, gl: str = "d3d12", out_root: Path = RUNS, log=print,
              without_tape: bool = False) -> Path:
    if without_tape:
        # Never choose a taped run as the previous best for this experiment.
        out_root = Path(out_root) / "without-tape"
    compare_to = None
    if compare:
        # A suite of this harness, by name: only folders under the runs folder are read.
        base = Path(out_root).resolve()
        cs = (base / Path(compare).name / "summary.json").resolve()
        if cs.parent.parent != base or not cs.is_file():
            raise SystemExit(f"--compare: no suite {Path(compare).name!r} with a summary.json under {base}")
        compare_to = json.loads(cs.read_text(encoding="utf-8"))
        if compare_to.get("level") != level:
            raise SystemExit(f"--compare: {compare} is {compare_to.get('level')}, this suite is {level}")
    known = P.load_models()
    RUN.check_image(image)
    bad = [m for m in models if m not in known]
    if bad:
        raise SystemExit(f"not in agent/models.json: {bad}")
    commit = BC._commit(ref)
    sets = truth_sets(truth_root, level, seeds)
    suite = f"{level}-{time.strftime('%Y%m%dT%H%M%S')}"
    man = P.manifest(suite=suite, level=level, seeds=seeds, models=models, runs=runs, ref=ref, commit=commit,
                     suite_budget=suite_budget, run_budget=run_budget, run_minutes=run_minutes, image=image,
                     truth_sets=sets, compare=compare)
    errs = P.validate_manifest(man)
    if errs:
        raise SystemExit("; ".join(errs))
    if without_tape:
        man["withoutTape"] = True
        for run in man["runs"]:
            run["withoutTape"] = True
    sd = out_root / suite
    sd.mkdir(parents=True)
    (sd / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    log(f"suite {suite}: {len(man['runs'])} run(s), {suite_budget} USD cap, at most {P.MAX_PARALLEL} at a time -> {sd}")
    budget = P.Budget(suite_budget)
    events = sd / "events.jsonl"

    def on_event(kind: str, d: dict) -> None:
        with open(events, "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": kind, **d}) + "\n")
        log(f"{kind}: {d}")

    outcomes = P.schedule(man["runs"], lambda r: RUN.execute(r, suite_dir=sd, ref=commit, image=image, models=known,
                                                            truth_root=truth_root, gl=gl, log=log),
                          budget, on_event=on_event)
    records = [o.record for o in outcomes if o.started]
    skipped = [{"run": o.run_id, "why": o.skipped} for o in outcomes if not o.started]
    oracles = {} if without_tape else {seed: CMP.oracle_floor(level, seed, truth_root / name, commit, log=log) for seed, name in sets.items()}
    s = summarize(man, records, skipped, oracles=oracles, history=out_root, compare_to=compare_to)
    (sd / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    md = summary_md(s, man)
    (sd / "summary.md").write_text(md, encoding="utf-8")
    log(md)
    return sd
