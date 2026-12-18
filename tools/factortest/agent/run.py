"""One agent run (README "Agent runs"; spec ``agent-evaluation-framework.md``, "A run").

1. A blind copy of Lite-STEP at the suite's commit (``blind_copy.py``), the seed's handoff built from its kept
   truth set (the renders as photos, the evidence as ``cli.py handoff`` writes it) and the brief.
2. A Docker network of the run's own, ``--internal``: no route out. On it, the run's gate (``gate.py``: the key,
   the allowlist, the dollar budget), which alone also sits on Docker's bridge.
3. The agent's container on the internal network only, read-only but for the blind copy (``/work``) and its
   own tmpfs ``/tmp`` and home; the GPU through WSL's ``/dev/dxg``. It starts a virtual display, records what
   the network lets through and that Datum draws, then runs pi with the model over the gate.
4. Stopped at the run's budget (the gate refuses past it and writes ``stop.json``) or its wall clock.
5. Kept in the run's folder: the blind copy with ``result.json``, the IFC, the deck, the write-up and pi's
   session; pi's event stream (``transcript.jsonl``); the gate's ledger; ``cost.json`` (the ledger, and
   OpenRouter's own figures for each generation); ``score.json`` (``score.py``); ``run.json``, with the reason
   it stopped.

The truth set is read on this side only. Nothing of it enters the blind copy but the photos and the evidence.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.factortest import blind_copy as BC  # noqa: E402
from tools.factortest.agent import brief as BRIEF  # noqa: E402
from tools.factortest.agent import harness_digest as HD  # noqa: E402

HERE = Path(__file__).resolve().parent
WINDOWS = os.name == "nt"
#: the WSL distribution whose Docker runs the containers, from Windows
WSL_DISTRO = os.environ.get("AH_WSL_DISTRO", "Ubuntu")


def _heavy_slot() -> Path | None:
    """The PC's slot script (``heavy-slot.sh`` in the workspace's ``worktrees/``): $AH_HEAVY_SLOT, else beside a
    worktree of this repository or in ``worktrees/`` beside its checkout; None when there is none."""
    given = os.environ.get("AH_HEAVY_SLOT")
    cands = [Path(given)] if given else [ROOT.parent / "heavy-slot.sh", ROOT.parent / "worktrees" / "heavy-slot.sh"]
    return next((c for c in cands if c.is_file()), None)


HEAVY_SLOT = _heavy_slot()
GIT_BASH = Path(os.environ.get("AH_GIT_BASH", "C:/Program Files/Git/bin/bash.exe"))
GATE_PORT = 8080
#: where blind copies are made (outside the repository, as blind_copy.py requires); each moves into its run's folder
#: when the run ends
WORK_ROOT = Path(os.environ.get("AH_WORK_ROOT") or Path(tempfile.gettempdir()) / "lite-step-agent-work")
POLL_S = 5.0


def docker() -> list[str]:
    return ["wsl.exe", "-d", WSL_DISTRO, "--", "docker"] if WINDOWS else ["docker"]


def docker_path(p: Path) -> str:
    """A host path as the Docker daemon sees it (WSL: ``C:\\x`` is ``/mnt/c/x``)."""
    p = Path(p).resolve()
    if not WINDOWS:
        return str(p)
    drive, rest = p.drive, p.as_posix()[len(p.drive):]
    return f"/mnt/{drive[0].lower()}{rest}"


def _env_with_key() -> dict:
    """This process's environment, with the OpenRouter key handed on to WSL by name (WSLENV), never by value."""
    env = dict(os.environ)
    if WINDOWS:
        names = [n for n in env.get("WSLENV", "").split(":") if n]
        if "OPENROUTER_API_KEY" not in [n.split("/")[0] for n in names]:
            names.append("OPENROUTER_API_KEY")
        env["WSLENV"] = ":".join(names)
    return env


def _docker(*args: str, check: bool = True, timeout: float = 300, **kw) -> subprocess.CompletedProcess:
    p = subprocess.run([*docker(), *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout, env=_env_with_key(), **kw)
    if check and p.returncode != 0:
        raise RuntimeError(f"docker {' '.join(args[:3])} failed ({p.returncode}): {p.stderr.strip()[-1500:]}")
    return p


class HeavySlot:
    """Two of the PC's heavy slots (``worktrees/heavy-slot.sh``), held by a Git Bash process for the run's life;
    none where the script is not (a Linux machine of its own)."""

    def __init__(self, who: str, n: int = 2):
        self.who, self.n, self.proc = who, n, None

    def __enter__(self):
        if not (WINDOWS and HEAVY_SLOT is not None and GIT_BASH.is_file()):
            return self
        script = "/" + HEAVY_SLOT.as_posix().replace(":", "", 1)  # C:/x -> /C/x for Git Bash
        who = re.sub(r"[^A-Za-z0-9 :._-]", "", self.who)
        self.proc = subprocess.Popen([str(GIT_BASH), "-c", f'. "{script}" "{who}" {self.n}; echo HELD; read _'],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        line = self.proc.stdout.readline()
        if line.strip() != "HELD":
            raise RuntimeError(f"the heavy slot was not taken: {line!r}")
        return self

    def __exit__(self, *exc):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(30)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()


# ── the blind copy ───────────────────────────────────────────────────────────


def prepare(work: Path, *, ref: str, level: str, truth_set: Path, without_tape: bool = False) -> dict:
    """The blind copy at ``ref`` in ``work``, with ``handoff/<level>/`` (from the kept truth set: the renders as
    the photos, the evidence as ``cli.py handoff`` writes it) and ``BRIEF.md``; both uncommitted."""
    from tools.factortest import cli as CLI
    commit = BC.make(work, ref)
    scene = json.loads((truth_set / "scene.json").read_text(encoding="utf-8"))
    cams = json.loads((truth_set / "cameras.json").read_text(encoding="utf-8"))["cameras"]
    spec, seed = scene["spec"], scene["seed"]
    if seed < 3:
        raise RuntimeError(f"{truth_set.name}: seed {seed} is a calibration seed; agent runs take 3 and up")
    handoff = work / "handoff" / level
    photos = {c["image"]: truth_set / "renders" / c["image"] for c in cams}
    nf = truth_set / "noise.json"
    tier = json.loads(nf.read_text(encoding="utf-8"))["tier"] if nf.is_file() else "T0"
    if tier != "T0":
        # the photos as the kept handoff had them: the same tier on the clean renders (deterministic per seed),
        # made outside the blind copy so the clean renders never reach it
        import tempfile
        from tools.factortest import noise as N
        made = N.apply(tier, spec, truth_set / "renders", [c["image"] for c in cams], seed,
                       Path(tempfile.mkdtemp(prefix=f"noise-{tier}-")))
        photos = {k: Path(v) for k, v in made.items()}
    if without_tape:
        if not spec.pop("tape", None):
            raise ValueError("cannot withhold a tape absent from the source scene")
    ev, said = CLI.write_handoff(spec, cams, seed, photos, handoff)
    (work / "BRIEF.md").write_text(BRIEF.brief(level, ev), encoding="utf-8", newline="\n")
    with open(work / ".git" / "info" / "exclude", "a", encoding="utf-8") as f:
        f.write("\n/handoff/\n/BRIEF.md\n/.pi-session/\n")
    return {"blindCommit": commit, "handoff": f"handoff/{level}", "evidence": said, "photos": len(ev["photos"]),
            "noise": tier}


# ── the containers ───────────────────────────────────────────────────────────


def names(run_id: str) -> dict:
    slug = re.sub(r"[^a-z0-9-]+", "-", run_id.lower())[:40] + "-" + os.urandom(3).hex()
    return {"net": f"ah-net-{slug}", "gate": f"ah-gate-{slug}", "agent": f"ah-agent-{slug}"}


def gate_config(model: dict, budget_usd: float, *, level: str | None = None, minutes: float | None = None,
                deadline_epoch: float | None = None) -> dict:
    """The gate's config. With ``minutes`` and ``deadline_epoch`` (when the harness stops the run, Unix time) the
    gate tells the agent the clock on each request and, in the last 10 minutes, to write its result now."""
    cfg = {"model": model["id"], "price": model["priceUsdPerToken"], "contextTokens": int(model["contextTokens"]),
           "budgetUsd": budget_usd, "port": GATE_PORT,
           "ledgerDir": "/gate", "policy": "/opt/harness/netpolicy.json", "timeoutS": 600}
    if model.get("reasoningEffort"):
        cfg["reasoningEffort"] = model["reasoningEffort"]
    if minutes and deadline_epoch:
        cfg.update({"minutes": float(minutes), "deadlineEpoch": float(deadline_epoch), "warnMinutesLeft": 10.0,
                    "resultPath": f"handoff/{level}/result.json" if level else "result.json"})
    return cfg


def agent_env(model: dict, level: str) -> list[str]:
    p = model["priceUsdPerToken"]
    env = {"AH_MODEL": model["id"], "AH_BRIEF": "BRIEF.md", "AH_GATE": f"http://gate:{GATE_PORT}/api/v1",  # NOSONAR - the internal net
           "AH_MAX_OUT": str(min(model["maxOutputTokens"], 32768)),
           "AH_CONTEXT": str(min(model["contextTokens"], 262144)),
           "AH_PRICE_IN": f"{p['prompt'] * 1e6:.6f}", "AH_PRICE_OUT": f"{p['completion'] * 1e6:.6f}",
           "AH_LEVEL": level}
    out = []
    for k, v in env.items():
        out += ["-e", f"{k}={v}"]
    return out


def image_mismatch(label: str | None, here: str) -> str | None:
    """Why an image built from other harness files than this checkout's cannot run it; None when it can."""
    if label == here:
        return None
    seen = f"harness {label}" if label else "no harness.digest label (built before 2026-12-18)"
    return (f"the image has {seen}, this checkout's harness is {here}: rebuild it with "
            "tools/factortest/agent/image/build.sh, or its runs use another gate, entry script or result check")


def check_image(image: str) -> None:
    """Refuses an image whose harness files are not this checkout's (harness_digest.py)."""
    p = _docker("image", "inspect", image, "--format", '{{index .Config.Labels "harness.digest"}}')
    why = image_mismatch(p.stdout.strip() or None, HD.digest())
    if why:
        raise SystemExit(f"{image}: {why}")


def model_answered(ledger: Path) -> dict:
    """The gate's model calls by HTTP status: ``{"ok": n answered (200), "failed": {status: n}}``. A run whose
    model never answered is ``model unavailable`` (2026-12-16: a provider's model_not_found ran a suite's runs
    to a clean exit with no tool call, then read as finished)."""
    ok, failed = 0, {}
    for row in read_jsonl(ledger) if ledger.is_file() else []:
        st = row.get("status")
        if st == 200:
            ok += 1
        else:
            failed[str(st)] = failed.get(str(st), 0) + 1
    return {"ok": ok, "failed": failed}

def run_containers(rd: Path, work: Path, *, image: str, model: dict, level: str, budget_usd: float, minutes: float,
                   gl: str = "d3d12", prompt: str | None = None) -> dict:
    """Gate and agent up, the agent waited on until it ends, its budget is spent or its clock runs out; then
    everything of the run's is removed. Returns the stop reason, exit code and times."""
    n = names(rd.name)
    gate_dir = rd / "gate"
    gate_dir.mkdir(exist_ok=True)
    (gate_dir / "config.json").write_text(json.dumps(gate_config(
        model, budget_usd, level=level if prompt is None else None, minutes=minutes if prompt is None else None,
        deadline_epoch=time.time() + minutes * 60.0), indent=1), encoding="utf-8")
    rec: dict = {"containers": n, "gl": gl}
    t0, t0_wall = time.monotonic(), time.time()
    try:
        _docker("network", "create", "--internal", n["net"])
        _docker("run", "-d", "--name", n["gate"], "--network", "bridge", "-e", "OPENROUTER_API_KEY",
                "-v", f"{docker_path(gate_dir)}:/gate", "--read-only", "--tmpfs", "/tmp", "--cpus", "0.5",  # NOSONAR - the container's own tmpfs
                "--memory", "512m", image, "python3", "/opt/harness/gate.py", "--config", "/gate/config.json")
        _docker("network", "connect", "--alias", "gate", n["net"], n["gate"])
        gpu = ["--device", "/dev/dxg", "-v", "/usr/lib/wsl:/usr/lib/wsl:ro"] if gl == "d3d12" else []
        argv = [*docker(), "run", "--name", n["agent"], "--network", n["net"], "--read-only",
                "--tmpfs", "/tmp:exec,mode=1777", "--tmpfs", "/home/agent:exec,uid=1000,gid=1000",
                *gpu, "-e", f"DATUM_GL={gl}", *agent_env(model, level),
                *(["-e", f"AH_PROMPT={prompt}"] if prompt else []),
                "-v", f"{docker_path(work)}:/work", "--cpus", "2", "--memory", "8g", "--pids-limit", "2048",
                image, "/opt/harness/entry.sh"]
        result = work / "handoff" / level / "result.json"
        with open(rd / "container-stderr.log", "w", encoding="utf-8") as err:
            rec["containersStartedAt"] = round(t0_wall, 3)
            proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=err, env=_env_with_key(),
                                    text=True, encoding="utf-8", errors="replace")
            reader = threading.Thread(target=_tee_transcript, args=(proc.stdout, rd, t0), daemon=True)
            reader.start()
            deadline = t0 + minutes * 60
            reason = None
            while proc.poll() is None:
                if "firstResultS" not in rec and result.is_file():
                    rec["firstResultS"] = round(time.monotonic() - t0, 1)
                if (gate_dir / "stop.json").is_file():
                    reason = "budget"
                elif time.monotonic() > deadline:
                    reason = "wall clock"
                if reason:
                    _docker("stop", "-t", "15", n["agent"], check=False, timeout=120)
                    try:
                        proc.wait(60)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    break
                time.sleep(POLL_S)
            rec["exitCode"] = proc.returncode
            reader.join(30)
        if "firstResultS" not in rec and result.is_file():
            rec["firstResultS"] = round(time.monotonic() - t0, 1)
        if reason is None:
            reason = "finished" if proc.returncode == 0 else "agent error"
            if (gate_dir / "stop.json").is_file():
                reason = "budget"
        answered = model_answered(gate_dir / "ledger.jsonl")
        rec["modelCalls"] = answered
        if reason == "finished" and answered["ok"] == 0:
            # the agent ends cleanly when every call fails: that is the model's provider, not a finished run
            reason = "model unavailable"
        rec["stopReason"] = reason
        rec["gateLog"] = _docker("logs", "--tail", "200", n["gate"], check=False).stderr[-4000:]
    finally:
        for c in (n["agent"], n["gate"]):
            _docker("rm", "-f", c, check=False)
        _docker("network", "rm", n["net"], check=False)
        rec["wallS"] = round(time.monotonic() - t0, 1)
    return rec


def _tee_transcript(stream, rd: Path, t0: float) -> None:
    """The agent container's stdout to ``transcript.jsonl`` as it comes, and to ``timeline.jsonl`` the second
    (from the containers' start) each line arrived, with its event type and tool call: pi's events carry no
    times, so this is where the run's timings come from (``timings``)."""
    with open(rd / "transcript.jsonl", "w", encoding="utf-8") as out, \
            open(rd / "timeline.jsonl", "w", encoding="utf-8") as tl:
        for ln in stream:
            t = round(time.monotonic() - t0, 3)
            out.write(ln)
            out.flush()
            ev: dict = {"t": t}
            if ln.startswith("{"):
                try:
                    doc = json.loads(ln)
                except ValueError:
                    doc = {}
                ev["type"] = doc.get("type")
                if doc.get("toolCallId"):
                    ev["call"] = doc["toolCallId"]
                    ev["tool"] = doc.get("toolName")
                    args = doc.get("args") or {}
                    if isinstance(args, dict) and "datum" in str(args.get("command") or ""):
                        ev["datum"] = True
                if ev["type"] == "message_update":
                    continue                       # thousands per run, and no use to the timings
            elif ln.startswith("[run] "):
                ev["type"] = "run:" + ln[6:].split(" ", 1)[0].strip()
            else:
                continue
            tl.write(json.dumps(ev) + "\n")


def timings(rd: Path, rec: dict) -> dict:
    """Where a run's wall time went, in seconds: ``wallS`` (containers up to all removed), ``startupS`` (to pi's
    start: network probe and Datum check), ``modelWaitS`` (the sum of the gate's request latencies), ``toolS``
    (the sum of tool executions; ``datumToolS`` those whose command names datum; ``toolByName``),
    ``restS`` (what is left: pi itself, overlap, the stop), ``firstResultS`` (when ``result.json`` was first seen,
    polled every 5 s). From ``timeline.jsonl`` when the run has one; a run from before it has only the wall, the
    model wait and an estimated start-up, and says ``approx``."""
    wall = rec.get("wallS")
    led = read_jsonl(rd / "gate" / "ledger.jsonl")
    model = round(sum(float(r.get("seconds") or 0.0) for r in led), 1)
    out: dict = {"wallS": wall, "modelWaitS": model, "requests": len(led), "firstResultS": rec.get("firstResultS")}
    tl = read_jsonl(rd / "timeline.jsonl")
    if tl:
        start = next((e["t"] for e in tl if e.get("type") == "run:pi"), None)
        open_: dict = {}
        tool, datum, by = 0.0, 0.0, {}
        for e in tl:
            if e.get("type") == "tool_execution_start":
                open_[e.get("call")] = e
            elif e.get("type") == "tool_execution_end" and e.get("call") in open_:
                b = open_.pop(e["call"])
                d = e["t"] - b["t"]
                tool += d
                by[b.get("tool")] = round(by.get(b.get("tool"), 0.0) + d, 1)
                if b.get("datum"):
                    datum += d
        out.update({"startupS": start, "toolS": round(tool, 1), "datumToolS": round(datum, 1), "toolByName": by,
                    "approx": False})
    else:
        start = None
        m = re.search(r"\[run\] pi start (\S+)", (rd / "transcript.jsonl").read_text(encoding="utf-8", errors="replace")
                      if (rd / "transcript.jsonl").is_file() else "")
        began = rec.get("containersStartedAt")
        if m and began is None and rec.get("ended") and wall:
            # before containersStartedAt was kept: the containers started a wall before the run's end, less the
            # moving and scoring after it (seconds)
            began = time.mktime(time.strptime(rec["ended"][:19], "%Y-%m-%dT%H:%M:%S")) - wall
        if m and began is not None:
            import calendar
            start = round(calendar.timegm(time.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ")) - began, 1)
        out.update({"startupS": start, "toolS": None, "datumToolS": None, "toolByName": None, "approx": True})
    if wall is not None and start is not None:
        out["restS"] = round(wall - start - model - (out["toolS"] or 0.0), 1)
    return out


# ── what a run leaves ────────────────────────────────────────────────────────


def read_jsonl(path: Path) -> list[dict]:
    out = []
    if path.is_file():
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if ln.startswith("{"):
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    pass
    return out


def generation_cost(gen_id: str, key: str, tries: int = 3) -> float | None:
    """OpenRouter's own figure for one generation (``/api/v1/generation``), in USD; None when it has none."""
    for k in range(tries):
        req = urllib.request.Request(f"https://openrouter.ai/api/v1/generation?id={gen_id}",
                                     headers={"Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                d = json.loads(r.read()).get("data") or {}
                return float(d["total_cost"]) if d.get("total_cost") is not None else None
        except (urllib.error.URLError, ValueError, KeyError, TimeoutError):
            time.sleep(2 + 3 * k)
    return None


def cost(rd: Path, budget_usd: float, *, lookup: bool = True) -> dict:
    ledger = read_jsonl(rd / "gate" / "ledger.jsonl")
    refused = read_jsonl(rd / "gate" / "refused.jsonl")
    led_cost = sum(float(x.get("costUsd") or 0.0) for x in ledger)
    out = {"requests": len(ledger), "refused": len(refused),
           "promptTokens": sum(int(x.get("promptTokens") or 0) for x in ledger),
           "completionTokens": sum(int(x.get("completionTokens") or 0) for x in ledger),
           "cachedTokens": sum(int(x.get("cachedTokens") or 0) for x in ledger),
           "usageMissing": sum(1 for x in ledger if x.get("usageMissing")),
           "ledgerUsd": led_cost, "budgetUsd": budget_usd,
           "refusedWhy": sorted({x.get("why", "")[:120] for x in refused})}
    key = os.environ.get("OPENROUTER_API_KEY", "")
    ids = [x["id"] for x in ledger if x.get("id")]
    if lookup and key and ids:
        found = [generation_cost(i, key) for i in ids]
        got = [f for f in found if f is not None]
        out["openrouterUsd"] = sum(got)
        out["openrouterFound"] = f"{len(got)} of {len(ids)}"
    # OpenRouter's own figures when it gave one for every generation; else the gate's ledger (the answers' usage)
    complete = bool(ids) and out.get("openrouterFound") == f"{len(ids)} of {len(ids)}"
    out["costUsd"] = out["openrouterUsd"] if complete else led_cost
    out["costFrom"] = "openrouter generation" if complete else "gate ledger"
    return out


def tools_used(transcript: list[dict]) -> dict:
    calls: dict[str, int] = {}
    turns = 0
    for ev in transcript:
        t = ev.get("type")
        if t == "tool_execution_start":
            name = ev.get("toolName") or (ev.get("tool") or {}).get("name") or "?"
            calls[name] = calls.get(name, 0) + 1
        elif t == "turn_end":
            turns += 1
    return {"toolCalls": sum(calls.values()), "byTool": calls, "turns": turns}


def run_lines(rd: Path) -> dict:
    """The entry script's own records (``[run] ...`` lines of the container's stdout)."""
    out: dict = {}
    t = rd / "transcript.jsonl"
    if not t.is_file():
        return out
    for ln in t.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("[run] network "):
            try:
                out["network"] = json.loads(ln[len("[run] network "):])
            except ValueError:
                out["network"] = ln
        elif ln.startswith("[run] datum-check "):
            try:
                out["datumCheck"] = json.loads(ln[len("[run] datum-check "):])
            except ValueError:
                out["datumCheck"] = ln
    return out


def find_ifc(work: Path, level: str) -> Path | None:
    """The IFC the run wrote: the newest ``.ifc`` git does not track (the copy's own examples are tracked), in the
    handoff first; None when the run wrote none."""
    tracked = set(subprocess.run(["git", "-C", str(work), "ls-files", "*.ifc"], capture_output=True, text=True,
                                 encoding="utf-8", errors="replace").stdout.split())
    cands = [p for p in work.rglob("*.ifc") if ".git" not in p.parts and "deck" not in p.parts
             and p.relative_to(work).as_posix() not in tracked]
    pref = [p for p in cands if f"handoff/{level}" in p.as_posix()] or cands
    return max(pref, key=lambda p: p.stat().st_mtime) if pref else None


def score_run(rd: Path, level: str, truth_set: Path, *, without_tape: bool = False) -> dict:
    from tools.factortest import score as SC
    work = rd / "work"
    result = work / "handoff" / level / "result.json"
    steps = {f: (work / "handoff" / level / f).exists() for f in ("result.json", "WRITEUP.md", "deck", "review")}
    steps["ifc"] = find_ifc(work, level) is not None
    out: dict = {"files": steps, "metricVersion": SC.METRIC_VERSION}
    if not result.is_file():
        out["scored"] = False
        out["why"] = "no result.json"
        return out
    ifc = find_ifc(work, level)
    try:
        s = SC.score(truth_set, result, ifc, without_tape=without_tape)
    except SC.ResultError as e:
        out.update(scored=False, why=f"refused by the scorer: {e}")
        return out
    except (SystemExit, Exception) as e:  # noqa: BLE001 - a result the scorer cannot take is recorded, not fatal
        out.update(scored=False, why=f"{type(e).__name__}: {e}")
        return out
    (rd / "score.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    h = s["honesty"]
    out.update(scored=True, honestyRms=(h["all"] or {}).get("rms"),
               honestyParametersRms=(h["parameters"] or {}).get("rms"),
               honestyCamerasRms=(h["cameras"] or {}).get("rms"),
               cameraPositionRmseM=s["cameras"]["positionRmseM"], cameraRotationMeanDeg=s["cameras"]["rotationMeanDeg"],
               cornerErrorMedianM=_corner_median(s), converged=(s.get("solve") or {}).get("converged"),
               **_scale(s), **_shape_fit(s), **_surface(s))
    return out


def _scale(s: dict) -> dict:
    """The run's scale as the suite reads it (``score.scale_verdict``). A result that claims no metres (its handoff
    held no scale) has a unit, not a scale error: both errors are None there, so no summary and no ratchet counts
    them."""
    v = s["scaleVerdict"]
    metres = v["claimsMetres"]
    return {"scaleErrorOfTheRun": s["alignment"]["scaleErrorOfTheRun"] if metres else None,
            "shapeFitScaleError": v["scaleError"] if v["runUnitFrom"] == "shapeFit" else None,
            "scaleReference": v["resultSays"], "runUnitM": v["runUnitM"], "scaleFlag": v["flag"]}


def _shape_fit(s: dict) -> dict:
    """The shape judged free of the cameras and the scale (``score.shape_fit``); None where the level's shape
    gives no fit of its own."""
    f = s["shapeFit"]
    cams = f.get("cameras") or {}
    return {"shapeFitRmsOverSize": f["rmsOverSize"], "shapeFitRmsM": f["rmsM"],
            "shapeFitCameraPositionRmseM": cams.get("positionRmseM"),
            "shapeFitCameraRotationMeanDeg": cams.get("rotationMeanDeg")}


def _surface(s: dict) -> dict:
    """A tube level's surface errors (``score.score_tube``), the ones the oracle floor divides."""
    tube = (s.get("shape") or {}).get("tube") or {}
    m2t, t2m = tube.get("modelToTruth") or {}, tube.get("truthToModel") or {}
    return {"surfaceModelToTruthMedianM": m2t.get("medianM"), "surfaceTruthToModelMedianM": t2m.get("medianM")}


def _corner_median(s: dict) -> float | None:
    boxes = (s.get("shape") or {}).get("boxes") or {}
    vals = [b["cornerErrorMedianM"] for b in boxes.values() if isinstance(b, dict) and "cornerErrorMedianM" in b]
    return float(sorted(vals)[len(vals) // 2]) if vals else None


def execute(run: dict, *, suite_dir: Path, ref: str, image: str, models: dict, truth_root: Path,
            gl: str = "d3d12", log=print) -> dict:
    """The whole run (module docstring); returns its record (``run.json``), which always names a stop reason.
    The blind copy is made under ``WORK_ROOT`` and moved to ``<run>/work`` when the run ends."""
    rd = suite_dir / run["id"]
    rd.mkdir(parents=True)
    work = WORK_ROOT / suite_dir.name / run["id"]
    rec: dict = {"runId": run["id"], "level": run["level"], "seed": run["seed"], "model": run["model"],
                 "repeat": run["repeat"], "budgetUsd": run["budgetUsd"], "minutes": run["minutes"],
                 "truthSet": run["truthSet"], "image": image, "ref": ref,
                 "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    truth_set = truth_root / run["truthSet"]
    try:
        rec["prepared"] = prepare(work, ref=ref, level=run["level"], truth_set=truth_set,
                                  without_tape=run.get("withoutTape", False))
        with HeavySlot(f"agent-harness: {run['id']}", 2):
            rec.update(run_containers(rd, work, image=image, model=models[run["model"]], level=run["level"],
                                      budget_usd=run["budgetUsd"], minutes=run["minutes"], gl=gl))
    except (Exception, SystemExit) as e:  # noqa: BLE001 - a run that fails is recorded with why; the suite goes on
        rec["stopReason"] = "harness error"
        rec["error"] = f"{type(e).__name__}: {e}"
    if work.is_dir():
        shutil.move(str(work), str(rd / "work"))
    rec["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    rec["cost"] = cost(rd, run["budgetUsd"])
    rec["costUsd"] = rec["cost"]["costUsd"]
    rec.update(run_lines(rd))
    rec["process"] = tools_used(read_jsonl(rd / "transcript.jsonl"))
    rec["timings"] = timings(rd, rec)
    rec["score"] = (score_run(rd, run["level"], truth_set, without_tape=run.get("withoutTape", False))
                    if (rd / "work").is_dir() else {"scored": False, "why": "no blind copy"})
    (rd / "run.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log(f"{run['id']}: {rec['stopReason']}, {rec.get('wallS', 0) / 60:.1f} min, {rec['costUsd']:.4f} USD, "
        f"scored {rec['score'].get('scored')}" + (f" (honesty {rec['score']['honestyRms']:.2f})"
                                                  if rec['score'].get('honestyRms') is not None else ""))
    return rec
