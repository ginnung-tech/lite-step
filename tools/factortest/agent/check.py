"""Does a model answer one tool call and one picture through pi, in the run's container? (README "Agent runs")

    python tools/factortest/cli.py agent-check [--models a,b] [--image ah-run:latest]

Each model gets the run's whole path (the internal network, the gate, pi), a folder holding one picture (a filled
square of one colour with a digit on it) and one instruction: open the picture with the read tool, then say the
colour and the digit. It passes when pi called ``read`` on the picture and the answer names both. 0.05 USD (more for a
model whose answers are dear: ``check_budget``) and four minutes per model. Writes ``runs/agent/checks/<time>/`` with each model's folder and ``checks.json``.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from tools.factortest.agent import plan as P
from tools.factortest.agent import run as RUN

HERE = Path(__file__).resolve().parent
COLOURS = {"red": (40, 40, 220), "blue": (220, 90, 30), "green": (60, 170, 40)}
PROMPT = ("Use your read tool to open the picture /work/check.png and look at it. Then answer with exactly one line: "
          "COLOUR=<the colour of the filled square> DIGIT=<the digit written on it>.")


def picture(path: Path, colour: str, digit: int) -> Path:
    import cv2
    import numpy as np
    img = np.full((360, 480, 3), 245, np.uint8)
    cv2.rectangle(img, (90, 40), (390, 320), COLOURS[colour], -1)
    cv2.putText(img, str(digit), (170, 270), cv2.FONT_HERSHEY_SIMPLEX, 7.0, (255, 255, 255), 18, cv2.LINE_AA)
    cv2.imwrite(str(path), img)
    return path


def assistant_text(events: list[dict]) -> str:
    out = []
    for ev in events:
        if ev.get("type") != "message_end":
            continue
        msg = ev.get("message") or {}
        if msg.get("role") != "assistant":
            continue
        for part in msg.get("content") or []:
            if isinstance(part, dict) and part.get("type") == "text":
                out.append(part.get("text") or "")
    return "\n".join(out)


def read_called(events: list[dict]) -> bool:
    for ev in events:
        if ev.get("type") == "tool_execution_start" and (ev.get("toolName") or "") == "read":
            if "check.png" in json.dumps(ev.get("args") or ev):
                return True
    return False


def verdict(events: list[dict], colour: str, digit: int) -> dict:
    text = assistant_text(events)
    said_colour = re.search(r"COLOU?R\s*=\s*([A-Za-z]+)", text, re.I)
    said_digit = re.search(r"DIGIT\s*=\s*(\d)", text, re.I)
    ok_read = read_called(events)
    ok_colour = bool(said_colour) and said_colour.group(1).lower() == colour
    ok_digit = bool(said_digit) and int(said_digit.group(1)) == digit
    return {"toolCall": ok_read, "colour": ok_colour, "digit": ok_digit, "pass": ok_read and ok_colour and ok_digit,
            "answer": text.strip()[-300:]}


def check_budget(model: dict) -> float:
    """What one model's check may spend: 0.05 USD, or room for three answers at the model's longest answer when
    that is more. The gate sets aside a request's longest possible answer before sending it, so a model whose
    output is dear was refused before its first call at a flat 0.05 (2026-12-18: Gemini Helium, $7.50 per 1M
    out, 0.25 USD held per request)."""
    hold = min(int(model["maxOutputTokens"]), 32768) * model["priceUsdPerToken"]["completion"]
    return round(max(0.05, 3 * hold), 4)


def check(models: list[str], *, image: str, out_root: Path, gl: str = "d3d12", log=print) -> dict:
    known = P.load_models()
    RUN.check_image(image)
    root = out_root / "checks" / time.strftime("%Y%m%dT%H%M%S")
    root.mkdir(parents=True)
    results = {}
    for i, m in enumerate(models):
        colour, digit = list(COLOURS)[i % len(COLOURS)], (7, 4, 9, 3, 6, 8)[i % 6]
        rd = root / re.sub(r"[^A-Za-z0-9.-]+", "-", m)
        (rd / "work").mkdir(parents=True)
        picture(rd / "work" / "check.png", colour, digit)
        budget = check_budget(known[m])
        rec: dict = {"model": m, "colour": colour, "digit": digit, "budgetUsd": budget}
        try:
            rec.update(RUN.run_containers(rd, rd / "work", image=image, model=known[m], level="check", budget_usd=budget,
                                          minutes=4, gl=gl, prompt=PROMPT))
        except Exception as e:  # noqa: BLE001 - a model that cannot be run fails its check, with why
            rec["error"] = f"{type(e).__name__}: {e}"
        events = RUN.read_jsonl(rd / "transcript.jsonl")
        rec.update(verdict(events, colour, digit))
        rec["cost"] = RUN.cost(rd, budget)
        rec.update(RUN.run_lines(rd))
        errors = [ev for ev in events if ev.get("type") in ("error",) or (ev.get("message") or {}).get("errorMessage")]
        if errors:
            rec["errors"] = [json.dumps(e)[:400] for e in errors[:3]]
        results[m] = rec
        log(f"{m}: {'PASS' if rec['pass'] else 'FAIL'} (read {rec['toolCall']}, colour {rec['colour']}, digit "
            f"{rec['digit']}; {rec['cost']['costUsd']:.5f} USD) {rec.get('error', '')} answer: {rec['answer'][:120]!r}")
    (root / "checks.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    log(f"checks written to {root / 'checks.json'}")
    return results
