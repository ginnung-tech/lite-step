"""The pure parts of an agent suite (README "Agent runs"): the models list, the suite's dollar cap, the scheduler
that runs at most two containers at a time, and the manifest. Nothing here starts a container or reads the
network; ``suite.py`` and ``run.py`` do.
"""
from __future__ import annotations

import json
import re
import threading
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models.json"
#: the hard cap of one suite, in USD (spec "Budget"); a suite may be given less, never more
SUITE_CAP_USD = 10.0
#: containers at a time: each holds two heavy slots of the PC (worktrees/heavy-slot.sh)
MAX_PARALLEL = 2
MANIFEST_VERSION = "1"
_MODEL_ID = re.compile(r"^[a-z0-9-]+/[A-Za-z0-9._-]+$")
_HF_ID = re.compile(r"^[A-Za-z0-9-]+/[A-Za-z0-9._-]+$")
#: why a run stopped; ``run.py`` names exactly one
STOP_REASONS = ("finished", "agent error", "budget", "wall clock", "harness error", "model unavailable")


class PlanError(ValueError):
    pass


# ── models ───────────────────────────────────────────────────────────────────


#: OpenRouter's ``reasoning.effort`` values a model may be run at (models.json ``reasoningEffort``)
REASONING_EFFORTS = ("minimal", "low", "medium", "high")


def validate_models(doc: object) -> list[str]:
    """Every reason ``models.json`` does not hold; empty when it does. Each model is small, takes pictures and calls
    tools, and states its price per token; it has open weights (a Hugging Face id) or says ``"weights": "closed"``,
    one or the other, never both and never neither."""
    errs: list[str] = []
    if not isinstance(doc, dict) or not isinstance(doc.get("models"), list) or not doc["models"]:
        return ["models.json: an object with a non-empty list `models`"]
    seen = set()
    for i, m in enumerate(doc["models"]):
        w = f"models[{i}]"
        if not isinstance(m, dict):
            errs.append(f"{w}: not an object")
            continue
        mid = m.get("id")
        if not isinstance(mid, str) or not _MODEL_ID.match(mid):
            errs.append(f"{w}.id: an OpenRouter id like vendor/name, got {mid!r}")
        elif mid in seen:
            errs.append(f"{w}.id: {mid} twice")
        seen.add(mid)
        if m.get("weights") == "closed":
            if "huggingFace" in m:
                errs.append(f"{w}: closed weights with a Hugging Face id; one or the other")
        elif "weights" in m:
            errs.append(f"{w}.weights: only \"closed\" (open weights are shown by `huggingFace`), got {m['weights']!r}")
        elif not isinstance(m.get("huggingFace"), str) or not _HF_ID.match(m["huggingFace"]):
            errs.append(f"{w}.huggingFace: the open weights' Hugging Face id (or \"weights\": \"closed\"), "
                        f"got {m.get('huggingFace')!r}")
        if not isinstance(m.get("input"), list) or not {"text", "image"} <= set(m["input"]):
            errs.append(f"{w}.input: must take text and image")
        if m.get("tools") is not True:
            errs.append(f"{w}.tools: must be true (tool calling)")
        p = m.get("priceUsdPerToken")
        if not isinstance(p, dict) or not all(isinstance(p.get(k), (int, float)) and not isinstance(p.get(k), bool)
                                              and 0 < p[k] < 1e-4 for k in ("prompt", "completion")):
            errs.append(f"{w}.priceUsdPerToken: prompt and completion, USD per token, above 0 and below 1e-4")
        if "reasoningEffort" in m and m["reasoningEffort"] not in REASONING_EFFORTS:
            errs.append(f"{w}.reasoningEffort: one of {', '.join(REASONING_EFFORTS)} (OpenRouter's reasoning.effort; "
                        f"absent: the provider's default), got {m['reasoningEffort']!r}")
        for k in ("contextTokens", "maxOutputTokens"):
            if not isinstance(m.get(k), int) or isinstance(m.get(k), bool) or m[k] <= 0:
                errs.append(f"{w}.{k}: a positive integer")
    return errs


def load_models(path: Path = MODELS) -> dict[str, dict]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    errs = validate_models(doc)
    if errs:
        raise PlanError("; ".join(errs))
    return {m["id"]: m for m in doc["models"]}


def cheapest(models: dict[str, dict], ids: list[str] | None = None) -> str:
    """The model whose prompt and completion together cost least per token (prompt counted 10 to 1: an agent
    reads far more than it writes)."""
    pool = ids or list(models)
    return min(pool, key=lambda i: 10 * models[i]["priceUsdPerToken"]["prompt"] + models[i]["priceUsdPerToken"]["completion"])


# ── the suite's budget ───────────────────────────────────────────────────────


class Budget:
    """The suite's dollars. A run is started only when what has been spent, plus the whole budget of every run
    still going, plus the new run's whole budget, stays within the cap: each run is stopped at its own budget
    (its gate refuses past it), so the suite cannot pass the cap. Thread-safe."""

    def __init__(self, cap_usd: float):
        if not 0 < cap_usd <= SUITE_CAP_USD:
            raise PlanError(f"a suite's budget is above 0 and at most {SUITE_CAP_USD} USD, got {cap_usd}")
        self.cap = float(cap_usd)
        self.spent = 0.0
        self.held: dict[str, float] = {}
        self._lock = threading.Lock()

    def try_hold(self, run_id: str, run_budget: float) -> bool:
        with self._lock:
            if run_id in self.held:
                raise PlanError(f"{run_id} holds the budget already")
            if self.spent + sum(self.held.values()) + run_budget > self.cap + 1e-12:
                return False
            self.held[run_id] = float(run_budget)
            return True

    def release(self, run_id: str, cost_usd: float | None) -> None:
        """The run is over: its hold goes, its cost is spent. A run whose cost is unknown counts its whole
        budget (never less than it may have spent)."""
        with self._lock:
            held = self.held.pop(run_id)
            self.spent += held if cost_usd is None else float(cost_usd)

    @property
    def left(self) -> float:
        with self._lock:
            return self.cap - self.spent - sum(self.held.values())


# ── the scheduler ────────────────────────────────────────────────────────────


@dataclass
class Outcome:
    run_id: str
    started: bool
    cost_usd: float | None = None
    record: dict = field(default_factory=dict)
    skipped: str | None = None


def schedule(runs: list[dict], execute: Callable[[dict], dict], budget: Budget, *,
             max_parallel: int = MAX_PARALLEL, on_event: Callable[[str, dict], None] | None = None) -> list[Outcome]:
    """Runs ``execute(run)`` for each run (each a dict with ``id`` and ``budgetUsd``), in order, at most
    ``max_parallel`` at a time, each only once the budget holds it. ``execute`` returns the run's record, with
    ``costUsd`` (None when unknown). A run the budget cannot hold waits for a running one to end; when none is
    running it is skipped (and so is every later one: the budget only shrinks). Returns an outcome per run, in
    the order given."""
    if max_parallel < 1 or max_parallel > MAX_PARALLEL:
        raise PlanError(f"max_parallel is 1 to {MAX_PARALLEL}, got {max_parallel}")
    say = on_event or (lambda _k, _d: None)
    outcomes = {r["id"]: Outcome(r["id"], False) for r in runs}
    queue = list(runs)
    live: dict[Future, dict] = {}
    with ThreadPoolExecutor(max_workers=max_parallel) as pool:
        while queue or live:
            while queue and len(live) < max_parallel:
                r = queue[0]
                if not budget.try_hold(r["id"], r["budgetUsd"]):
                    break
                queue.pop(0)
                say("start", {"run": r["id"], "budgetLeftUsd": budget.left})
                outcomes[r["id"]].started = True
                live[pool.submit(execute, r)] = r
            if not live:
                for r in queue:
                    outcomes[r["id"]].skipped = (f"the suite's budget ({budget.cap:.2f} USD, {budget.spent:.4f} "
                                                 f"spent) cannot hold its {r['budgetUsd']:.2f} USD")
                    say("skip", {"run": r["id"], "why": outcomes[r["id"]].skipped})
                break
            done, _ = wait(live, return_when=FIRST_COMPLETED)
            for f in done:
                r = live.pop(f)
                try:
                    rec = f.result()
                except Exception as e:  # noqa: BLE001 - a run that raised still frees its slot, at its whole budget
                    rec = {"runId": r["id"], "stopReason": "harness error", "error": f"{type(e).__name__}: {e}",
                           "costUsd": None}
                budget.release(r["id"], rec.get("costUsd"))
                o = outcomes[r["id"]]
                o.cost_usd, o.record = rec.get("costUsd"), rec
                say("end", {"run": r["id"], "stopReason": rec.get("stopReason"), "costUsd": rec.get("costUsd"),
                            "spentUsd": budget.spent})
    return [outcomes[r["id"]] for r in runs]


# ── the manifest ─────────────────────────────────────────────────────────────


def run_ids(level: str, seeds: list[int], models: list[str], runs: int) -> list[dict]:
    """One entry per (model, seed, repeat), ids that sort and name what they are:
    ``<level>-s<seed>-<model name>-r<k>``."""
    out = []
    for m in models:
        short = re.sub(r"[^A-Za-z0-9.-]+", "-", m.split("/", 1)[1])
        for s in seeds:
            for k in range(1, runs + 1):
                out.append({"id": f"{level}-s{s}-{short}-r{k}", "level": level, "seed": s, "model": m, "repeat": k})
    return out


def manifest(*, suite: str, level: str, seeds: list[int], models: list[str], runs: int, ref: str, commit: str,
             suite_budget: float, run_budget: float, run_minutes: float, image: str, truth_sets: dict[int, str],
             compare: str | None = None) -> dict:
    """The suite's manifest: what was asked, at which commit, under which caps, and every run planned."""
    if not seeds or any(s < 3 for s in seeds):
        raise PlanError(f"agent runs take blind seeds (3 and up), never the calibration seeds 0 to 2: {seeds}")
    if runs < 1:
        raise PlanError("--runs is at least 1")
    if run_budget > suite_budget:
        raise PlanError(f"a run's budget ({run_budget}) is above the suite's ({suite_budget})")
    if not 0 < run_minutes <= 24 * 60:
        raise PlanError(f"a run's wall clock is above 0 and at most a day, got {run_minutes} minutes")
    planned = run_ids(level, seeds, models, runs)
    for p in planned:
        p["budgetUsd"] = run_budget
        p["minutes"] = run_minutes
        p["truthSet"] = truth_sets[p["seed"]]
    return {"version": MANIFEST_VERSION, "suite": suite, "level": level, "seeds": seeds, "models": models,
            "runsPerSeed": runs, "ref": ref, "commit": commit, "image": image, "compare": compare,
            "budget": {"suiteUsd": suite_budget, "suiteCapUsd": SUITE_CAP_USD, "runUsd": run_budget,
                       "runMinutes": run_minutes, "maxParallel": MAX_PARALLEL},
            "runs": planned}


def validate_manifest(doc: dict) -> list[str]:
    errs = []
    for k in ("version", "suite", "level", "seeds", "models", "ref", "commit", "budget", "runs"):
        if k not in doc:
            errs.append(f"manifest: no {k}")
    if errs:
        return errs
    b = doc["budget"]
    if b["suiteUsd"] > SUITE_CAP_USD:
        errs.append(f"manifest: the suite's budget {b['suiteUsd']} is above the cap {SUITE_CAP_USD}")
    if b["maxParallel"] > MAX_PARALLEL:
        errs.append(f"manifest: {b['maxParallel']} containers at a time; at most {MAX_PARALLEL}")
    ids = [r["id"] for r in doc["runs"]]
    if len(set(ids)) != len(ids):
        errs.append("manifest: a run id twice")
    if any(r["seed"] < 3 for r in doc["runs"]):
        errs.append("manifest: a calibration seed (0 to 2) in a run")
    return errs
