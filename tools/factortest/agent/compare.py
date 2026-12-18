"""The evaluation framework's baselines (spec ``agent-evaluation-framework``, "The two baselines" and "A suite"):

- **the oracle floor**: what the pixels allow when the model is known. For a tube level (a truth set whose
  ``scene.json`` holds a ``tube``) it is ``simulate_trace.run(oracle=True)``: the real snap of a trace that follows the
  true outline, the true cameras, the fit started from the true tube. Its surface errors are the floor each run's are
  divided by. Computed once per level, seed and harness commit, then cached in ``runs/oracle/``. A level with no oracle
  yet says so (``oracle: {"built": false, "why": ...}``), never a made-up floor.
- **the previous best** (a ratchet): for each model and seed, the earlier suite of the same level whose runs did best
  on the headline metric; this suite is compared with it, paired per seed.
- **``--compare``**: this suite against a named earlier one, paired per seed, with a bootstrap interval per metric;
  each change is ``better``, ``worse`` or ``unresolved``.

Every metric is read as a badness, lower is better: errors as they are, a scale error by its size, and an honesty
ratio (error over sigma, RMS) by how far it is from 1 in log terms, since 1 is honest and both sides of it are wrong.
A run whose result claims no metres (its handoff held no scale) carries no scale error at all (None in its row):
its unit is a fact, and no comparison counts it.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORACLE_DIR = HERE.parent / "runs" / "oracle"
#: the metric a "best" suite is chosen by
HEADLINE = "cameraPositionRmseM"
#: (key, label, how it is read as a badness)
METRICS = (("honestyRms", "error over sigma, RMS of all", "honesty"),
           ("honestyParametersRms", "error over sigma, shape", "honesty"),
           ("honestyCamerasRms", "error over sigma, cameras", "honesty"),
           ("cameraPositionRmseM", "camera position RMSE, m", "error"),
           ("cameraRotationMeanDeg", "camera rotation mean, deg", "error"),
           ("cornerErrorMedianM", "corner error median, m", "error"),
           ("scaleErrorOfTheRun", "scale error of the run", "size"),
           ("shapeFitRmsOverSize", "shape alone: RMS over the building's size", "error"),
           ("shapeFitScaleError", "shape alone: scale error of the run", "size"),
           ("shapeFitCameraPositionRmseM", "camera position RMSE after the shape's fit, m", "error"),
           ("shapeFitCameraRotationMeanDeg", "camera rotation mean after the shape's fit, deg", "error"),
           ("surfaceModelToTruthMedianM", "model to truth, median m", "error"),
           ("surfaceTruthToModelMedianM", "truth to model, median m", "error"))
#: the metrics that are a scale error: a run that claims no metres has none, whatever its row holds
SCALE_KEYS = ("scaleErrorOfTheRun", "shapeFitScaleError")
#: a run's surface metric -> the oracle's
ORACLE_KEYS = {"surfaceModelToTruthMedianM": "modelToTruthMedianM", "surfaceTruthToModelMedianM": "truthToModelMedianM"}
BOOTSTRAP = 2000
CONFIDENCE = 0.95


def badness(how: str, v) -> float | None:
    if v is None or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        return None
    v = float(v)
    if how == "honesty":
        return abs(math.log(v)) if v > 0 else None
    return abs(v) if how == "size" else v


def _by_seed(rows: list[dict], model: str, key: str, how: str) -> dict[int, list[float]]:
    out: dict[int, list[float]] = {}
    for r in rows:
        if r.get("model") != model or not r.get("scored") or (key in SCALE_KEYS and r.get("scaleReference") == "none"):
            continue
        b = badness(how, r.get(key))
        if b is not None:
            out.setdefault(int(r["seed"]), []).append(b)
    return out


def paired_bootstrap(old: dict[int, list[float]], new: dict[int, list[float]], *, n: int = BOOTSTRAP,
                     rng_seed: int = 0, confidence: float = CONFIDENCE) -> dict:
    """``new`` against ``old``, paired per seed: the mean over shared seeds of (median of new runs - median of old
    runs), and its bootstrap interval (runs resampled within each seed, seeds resampled too when there are several).
    Below 0 is better. ``unresolved`` when the interval holds 0 or no seed is shared."""
    seeds = sorted(set(old) & set(new))
    if not seeds:
        # say which: an earlier suite with nothing scored is not one run on other seeds
        why = ("the earlier suite has no scored run with this figure" if not old else
               "this suite has no scored run with this figure" if not new else "no shared seed")
        return {"seeds": 0, "diff": None, "low": None, "high": None, "verdict": "unresolved", "why": why}

    def diff(sample_seeds, pick) -> float:
        return float(np.mean([np.median(pick(new[s])) - np.median(pick(old[s])) for s in sample_seeds]))
    point = diff(seeds, lambda v: v)
    rng = np.random.default_rng(rng_seed)
    draws = []
    for _ in range(n):
        ss = [seeds[i] for i in rng.integers(0, len(seeds), len(seeds))] if len(seeds) > 1 else seeds
        draws.append(diff(ss, lambda v: np.asarray(v)[rng.integers(0, len(v), len(v))]))
    tail = (1 - confidence) / 2
    low, high = (float(x) for x in np.quantile(draws, [tail, 1 - tail]))
    verdict = "better" if high < 0 else "worse" if low > 0 else "unresolved"
    return {"seeds": len(seeds), "diff": point, "low": low, "high": high, "verdict": verdict}


def _version(rows):
    versions = {r.get("metricVersion") for r in rows if r.get("scored", True)}
    if len(versions) > 1:
        raise ValueError("incompatible metric versions: rescore both suites with the same scorer")
    return next(iter(versions), None)


def compare_rows(new_rows: list[dict], old_rows: list[dict], models: list[str]) -> dict:
    """Per model and metric, ``paired_bootstrap`` of the new rows against the old."""
    _version([*new_rows, *old_rows])
    out: dict = {}
    for m in models:
        per = {}
        for key, label, how in METRICS:
            a, b = _by_seed(old_rows, m, key, how), _by_seed(new_rows, m, key, how)
            if a or b:
                per[key] = {"label": label, **paired_bootstrap(a, b)}
        out[m] = per
    return out


def _suites(root: Path, level: str, exclude: str | None) -> list[tuple[str, dict]]:
    found = []
    for sj in sorted(root.glob("*/summary.json")):
        s = json.loads(sj.read_text(encoding="utf-8"))
        if s.get("level") == level and s.get("suite") != exclude:
            found.append((s["suite"], s))
    return found


def previous_best(root: Path, level: str, model: str, seed: int, exclude: str | None = None, *, metric_version=None) -> tuple[str, list[dict]] | None:
    """The earlier suite of ``level`` whose scored runs of ``model`` on ``seed`` have the lowest median headline, and
    those runs; None when there is none."""
    best = None
    for name, s in _suites(root, level, exclude):
        rows = [r for r in s.get("runs", []) if r.get("model") == model and r.get("seed") == seed and r.get("scored")
                and r.get("metricVersion") == metric_version
                and badness("error", r.get(HEADLINE)) is not None]
        if not rows:
            continue
        med = statistics.median(r[HEADLINE] for r in rows)
        if best is None or med < best[0]:
            best = (med, name, rows)
    return None if best is None else (best[1], best[2])


def ratchet(rows: list[dict], root: Path, level: str, models: list[str], suite: str) -> dict:
    """Per model: this suite against the previous best of each seed (spec: a change fails when it is worse by more
    than the paired bootstrap interval allows). ``failed`` names the metrics that came out ``worse``."""
    out: dict = {}
    version = _version(rows)
    for m in models:
        seeds = sorted({int(r["seed"]) for r in rows if r.get("model") == m})
        old_rows, against = [], {}
        for s in seeds:
            pb = previous_best(root, level, m, s, exclude=suite, metric_version=version)
            if pb:
                against[s] = pb[0]
                old_rows += pb[1]
        if not old_rows:
            out[m] = {"against": {}, "metrics": {}, "failed": [], "why": "no earlier suite of this level, model, seed and metric version"}
            continue
        per = compare_rows([r for r in rows if r.get("model") == m], old_rows, [m])[m]
        out[m] = {"against": against, "metrics": per, "failed": [k for k, v in per.items() if v["verdict"] == "worse"]}
    return out


def oracle_floor(level: str, seed: int, truth_set: Path, commit: str, *, cache: Path = ORACLE_DIR,
                 rounds: int = 3, log=print) -> dict:
    """The oracle's errors for one level and seed at one harness commit, cached. ``built: false`` with why when the
    level has no oracle yet."""
    scene = json.loads((truth_set / "scene.json").read_text(encoding="utf-8"))
    if not scene.get("tube"):            # a box or sphere level's scene.json has "tube": null
        return {"built": False, "why": f"{level}: the oracle is built for tube levels only so far (no tube in the scene)"}
    cache.mkdir(parents=True, exist_ok=True)
    kept = cache / f"{level}-s{seed}-{commit[:12]}.json"
    if kept.is_file():
        return json.loads(kept.read_text(encoding="utf-8"))
    from tools.factortest import simulate_trace as ST
    log(f"oracle {level} seed {seed} at {commit[:7]}: the true outline snapped, true cameras, the true tube to start")
    report = ST.run(truth_set, cache / f"{level}-s{seed}-{commit[:12]}", rounds=rounds, oracle=True)
    out = {"built": True, "level": level, "seed": seed, "commit": commit, **report["fit"]}
    kept.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def over_oracle(rows: list[dict], oracles: dict[int, dict]) -> None:
    """Adds ``<metric>OverOracle`` to each row whose seed has a built oracle: the run's surface error over the
    floor's (1 is as good as the pixels allow)."""
    for r in rows:
        o = oracles.get(int(r["seed"])) or {}
        if not o.get("built"):
            continue
        for run_key, oracle_key in ORACLE_KEYS.items():
            v, f = r.get(run_key), o.get(oracle_key)
            r[f"{run_key}OverOracle"] = (float(v) / float(f)) if v is not None and f else None


def compare_md(title: str, cmp: dict) -> list[str]:
    lines = ["", f"## {title}", ""]
    for m, per in cmp.items():
        lines.append(f"- **{m}**" + (f": {per['why']}" if "why" in per and not per.get("metrics") else ""))
        metrics = per.get("metrics", per) if isinstance(per, dict) else {}
        for key, v in metrics.items():
            if not isinstance(v, dict) or "verdict" not in v:
                continue
            if v["diff"] is None:
                lines.append(f"  - {v['label']}: unresolved ({v.get('why')})")
            else:
                lines.append(f"  - {v['label']}: **{v['verdict']}**, {v['diff']:+.3f} ({v['low']:+.3f} to {v['high']:+.3f}, "
                             f"{v['seeds']} seed(s))")
    return lines
