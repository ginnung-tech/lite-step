"""``cli.py agent-suite`` (README "Agent runs"): x runs of y models on blind seeds of one level, two containers at
a time, under the suite's dollar cap; each run scored by ``score.py``. Writes ``runs/agent/<suite>/``:
``manifest.json``, one folder per run, ``summary.json`` and ``summary.md``.

Not built yet (a second PR): the oracle factor graph (the floor each truth metric is divided by), the previous
best run as a ratchet, and ``--compare``'s paired bootstrap.
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from tools.factortest import blind_copy as BC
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
           ("scaleErrorOfTheRun", "scale error of the run"))


def summarize(man: dict, records: list[dict], skipped: list[dict]) -> dict:
    rows = []
    for r in records:
        sc = r.get("score") or {}
        rows.append({"run": r["runId"], "model": r["model"], "seed": r["seed"], "stopReason": r.get("stopReason"),
                     "wallMin": round((r.get("wallS") or 0) / 60, 1), "costUsd": r.get("costUsd"),
                     "toolCalls": (r.get("process") or {}).get("toolCalls"), "scored": sc.get("scored", False),
                     "why": sc.get("why"), "files": sc.get("files"),
                     **{k: sc.get(k) for k, _ in METRICS}, "error": r.get("error"),
                     "timings": r.get("timings")})
    per_model = {}
    for m in man["models"]:
        mine = [x for x in rows if x["model"] == m]
        per_model[m] = {"runs": len(mine), "scored": sum(1 for x in mine if x["scored"]),
                        "stopReasons": {s: sum(1 for x in mine if x["stopReason"] == s) for s in P.STOP_REASONS
                                        if any(x["stopReason"] == s for x in mine)},
                        "costUsd": sum(x["costUsd"] or 0 for x in mine),
                        **{k: _stats([x[k] for x in mine]) for k, _ in METRICS}}
    return {"suite": man["suite"], "level": man["level"], "commit": man["commit"], "runs": rows, "skipped": skipped,
            "perModel": per_model, "costUsd": sum(x["costUsd"] or 0 for x in rows),
            "deferred": ["oracle factor graph (ratio to the floor)", "previous best (ratchet)",
                         "--compare paired bootstrap"]}


def _f(v, fmt="{:.3f}") -> str:
    return "n/a" if v is None else fmt.format(v)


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
    skipped = json.loads(old.read_text(encoding="utf-8")).get("skipped", []) if old.is_file() else []
    s = summarize(man, recs, skipped)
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
             "| scale err |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["runs"]:
        lines.append(f"| {r['run']} | {r['stopReason']} | {r['wallMin']} | {_f(r['costUsd'], '{:.4f}')} | "
                     f"{r['toolCalls']} | {'yes' if r['scored'] else 'no: ' + str(r['why'])} | "
                     f"{_f(r['honestyRms'], '{:.2f}')} | {_f(r['honestyParametersRms'], '{:.2f}')} | "
                     f"{_f(r['honestyCamerasRms'], '{:.2f}')} | {_f(r['cameraPositionRmseM'])} | "
                     f"{_f(r['cornerErrorMedianM'])} | {_f(r['scaleErrorOfTheRun'], '{:+.3f}')} |")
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
    lines += ["", "Not built yet: " + "; ".join(s["deferred"]) + "."]
    return "\n".join(lines) + "\n"


def run_suite(*, level: str, seeds: list[int], models: list[str], runs: int, ref: str, image: str,
              suite_budget: float, run_budget: float, run_minutes: float, truth_root: Path,
              compare: str | None = None, gl: str = "d3d12", out_root: Path = RUNS, log=print) -> Path:
    if compare:
        raise SystemExit("--compare (the paired bootstrap against an earlier suite) is not built yet: a second PR")
    known = P.load_models()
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
    s = summarize(man, records, skipped)
    (sd / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    md = summary_md(s, man)
    (sd / "summary.md").write_text(md, encoding="utf-8")
    log(md)
    return sd
