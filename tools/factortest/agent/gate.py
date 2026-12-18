"""The run's only way out: a reverse proxy that holds the OpenRouter key and the run's dollar budget.

It runs in a container of its own (README "Agent runs"), on two networks: the run's internal network, where the
agent's container can reach it as ``gate``, and Docker's bridge, the only route to the internet. The agent's
container is on the internal network alone, so it has no route anywhere else; this gate is the one door, and it
opens only onto the upstream and the paths ``netpolicy.json`` names.

What it does to each request from the agent:

- refuses any path the policy does not list, and any method but GET and POST (403);
- forwards to ``https://<upstream><path>`` whatever host the request named: the upstream is fixed here;
- strips the agent's own authorization and puts the key in (``OPENROUTER_API_KEY``, from this container's
  environment only; the agent's container never has it);
- on a chat completion, refuses another model than the run's (403) and asks OpenRouter for the usage with its
  cost (``usage: {include: true}``; streamed, ``stream_options.include_usage``);
- sets the model's reasoning level when models.json gives one (``reasoning: {effort}``, config ``reasoningEffort``);
- refuses the request (402) when the dollars spent plus what this request could cost (``reserve_usd``) would pass
  the run's budget, and writes ``stop.json`` (``reason: budget``), which the harness reads to end the run;
- tells the agent the run's clock (``clock_note``): given the config's ``deadlineEpoch``, each chat request
  carries a last user line with the minutes used and left, and in the last ``warnMinutesLeft`` minutes the order
  to write the result file now. The agent has no other sense of time, and without it runs met the wall still
  exploring, with nothing written.

Every answer's usage (tokens, cost, the generation id) is appended to ``ledger.jsonl``; every refusal to
``refused.jsonl``. Standard library only: it runs in the run image with nothing else.

    python3 gate.py --config /gate/config.json
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import ssl
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
#: the tokens a request's prompt is taken to hold per character of its body, for the reserve (base64 pictures are
#: counted as text: far more than their real tokens, so the reserve errs high)
TOKENS_PER_CHAR = 0.25
#: what an answer is reserved for when the request names no max_tokens
DEFAULT_MAX_TOKENS = 16384


def load_policy(path: Path | None = None) -> dict:
    """The allowlist (``netpolicy.json``), checked: ``upstream`` a bare host name, ``paths`` absolute path
    prefixes, ``methods`` from GET and POST. A policy that does not hold raises ValueError."""
    doc = json.loads((path or HERE / "netpolicy.json").read_text(encoding="utf-8"))
    errs = []
    up = doc.get("upstream")
    if not isinstance(up, str) or not up or any(c in up for c in "/:@ ") or "." not in up:
        errs.append(f"upstream must be a bare host name, got {up!r}")
    paths = doc.get("paths")
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) and p.startswith("/") and ".." not in p
                                                           for p in paths):
        errs.append("paths must be a non-empty list of absolute path prefixes without '..'")
    methods = doc.get("methods")
    if not isinstance(methods, list) or not methods or not set(methods) <= {"GET", "POST"}:
        errs.append("methods must be a non-empty list from GET and POST")
    if errs:
        raise ValueError("; ".join(errs))
    return doc


def allowed(policy: dict, method: str, path: str) -> bool:
    """Whether the policy lets ``method path`` through. The query is not part of the match; a path with ``..``
    or a scheme or host in it is refused."""
    bare = path.split("?", 1)[0]
    if ".." in bare or "//" in bare or not bare.startswith("/"):
        return False
    return method in policy["methods"] and any(bare == p or bare.startswith(p.rstrip("/") + "/") for p in policy["paths"])


def reserve_usd(body_chars: int, max_tokens: int | None, price: dict, context_tokens: int | None = None) -> float:
    """The most this request is taken to cost: its body's characters as prompt tokens, plus its answer at
    ``max_tokens`` (``DEFAULT_MAX_TOKENS`` when none), at ``price`` (USD per token: ``prompt``, ``completion``).
    The prompt is at most the model's ``context_tokens``: no request can hold more. Without that cap a session
    that has looked at many pictures (base64, counted as text) was reserved 60 times its real prompt and refused
    while far under budget (2026-12-14: 1.08 USD reserved for a 177k-token prompt that cost 0.0008)."""
    out = max_tokens if isinstance(max_tokens, int) and max_tokens > 0 else DEFAULT_MAX_TOKENS
    prompt = body_chars * TOKENS_PER_CHAR
    if isinstance(context_tokens, int) and context_tokens > 0:
        prompt = min(prompt, context_tokens)
    return prompt * float(price["prompt"]) + out * float(price["completion"])


CHECK = "python /opt/harness/check_result.py"
#: what the agent is told when the gate refuses (the why, with the request's own text, goes to refused.jsonl)
REFUSALS = {400: "refused by the run's gate: the body is not JSON",
            402: "refused by the run's gate: the run's budget would be passed; the run stops",
            403: "refused by the run's gate: not on its allowlist, or not this run's model"}


def clock_note(elapsed_s: float, minutes: float, result_path: str, warn_left: float = 10.0) -> str:
    """The line the agent is given about the run's clock, ``elapsed_s`` seconds into a run of ``minutes``.
    Before half time: minutes used and left. From half time: also to write ``result_path`` if it is not there.
    In the last ``warn_left`` minutes: stop exploring and write it now; what is there at the end is scored."""
    used = max(0.0, elapsed_s / 60.0)
    left = max(0.0, minutes - used)
    head = f"[run clock] {used:.0f} of {minutes:.0f} minutes used, {left:.0f} left."
    if left <= warn_left:
        return (f"{head} The run is stopped in {left:.0f} minutes. Stop exploring now: write {result_path} from "
                f"your best solve so far, even a rough one, before anything else, and run `{CHECK} {result_path}` "
                f"until it says ok; then improve it only if time is left. What is in that folder when the clock "
                f"runs out is what is scored; a file the check refuses scores nothing.")
    if used >= minutes / 2:
        return (f"{head} If {result_path} is not written yet, write a first one from your current solve now and "
                f"run `{CHECK} {result_path}` until it says ok, then improve it.")
    return head


def with_note(messages: list, note: str) -> list:
    """``messages`` with ``note`` as the last user text: added to a last user message, or as a new one."""
    out = list(messages)
    last = out[-1] if out and isinstance(out[-1], dict) else None
    if last is not None and last.get("role") == "user":
        c = last.get("content")
        if isinstance(c, str):
            out[-1] = {**last, "content": c + "\n\n" + note}
        elif isinstance(c, list):
            out[-1] = {**last, "content": [*c, {"type": "text", "text": note}]}
        else:
            out.append({"role": "user", "content": note})
    else:
        out.append({"role": "user", "content": note})
    return out


class Ledger:
    """The run's spending, kept in ``folder``: ``ledger.jsonl`` (one line per answer), ``refused.jsonl`` and
    ``stop.json``. Thread-safe; the spent total survives a restart of the gate (it is read back)."""

    def __init__(self, folder: Path, budget_usd: float):
        self.folder, self.budget = Path(folder), float(budget_usd)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.spent = 0.0
        self.pending = 0.0
        led = self.folder / "ledger.jsonl"
        if led.is_file():
            for ln in led.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    self.spent += float(json.loads(ln).get("costUsd") or 0.0)

    def _append(self, name: str, rec: dict) -> None:
        with open(self.folder / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def admit(self, reserve: float) -> bool:
        """Takes ``reserve`` from the budget for a request in flight, or refuses it (and writes ``stop.json``)
        when spent, in flight and this reserve together would pass the budget."""
        with self.lock:
            if self.spent + self.pending + reserve > self.budget:
                self._stop(reserve)
                return False
            self.pending += reserve
            return True

    def _stop(self, reserve: float) -> None:
        stop = self.folder / "stop.json"
        if not stop.is_file():
            stop.write_text(json.dumps({"reason": "budget", "spentUsd": self.spent, "pendingUsd": self.pending,
                                        "reserveUsd": reserve, "budgetUsd": self.budget,
                                        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}), encoding="utf-8")

    def settle(self, reserve: float, rec: dict) -> None:
        with self.lock:
            self.pending -= reserve
            self.spent += float(rec.get("costUsd") or 0.0)
            self._append("ledger.jsonl", {**rec, "spentUsd": self.spent})

    def refuse(self, rec: dict) -> None:
        with self.lock:
            self._append("refused.jsonl", rec)


def usage_record(usage: dict | None, gen_id: str | None, model: str | None, status: int, seconds: float) -> dict:
    """One ledger line from an answer's ``usage`` (OpenRouter's: tokens and ``cost`` in USD)."""
    u = usage or {}
    details = u.get("prompt_tokens_details") or {}
    return {"id": gen_id, "model": model, "status": status, "seconds": round(seconds, 3),
            "promptTokens": u.get("prompt_tokens"), "completionTokens": u.get("completion_tokens"),
            "cachedTokens": details.get("cached_tokens"), "costUsd": u.get("cost"),
            "usageMissing": not u}


def sse_usage(lines: list[bytes]) -> tuple[dict | None, str | None]:
    """The usage and the generation id from a streamed answer's ``data:`` lines (the last chunk with a usage)."""
    usage, gen = None, None
    for ln in lines:
        s = ln.strip()
        if not s.startswith(b"data:"):
            continue
        payload = s[5:].strip()
        if payload == b"[DONE]":
            continue
        try:
            doc = json.loads(payload)
        except ValueError:
            continue
        gen = doc.get("id") or gen
        if doc.get("usage"):
            usage = doc["usage"]
    return usage, gen


def make_handler(cfg: dict, policy: dict, ledger: Ledger, key: str, connect=None):
    upstream = policy["upstream"]
    model = cfg["model"]
    price = cfg["price"]
    context_tokens = cfg.get("contextTokens")
    deadline = cfg.get("deadlineEpoch")
    minutes = cfg.get("minutes")
    result_path = cfg.get("resultPath") or "result.json"
    warn_left = float(cfg.get("warnMinutesLeft", 10.0))
    effort = cfg.get("reasoningEffort")

    def default_connect():
        ctx = ssl.create_default_context()
        ctx.check_hostname = True
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        return http.client.HTTPSConnection(upstream, 443, timeout=cfg.get("timeoutS", 600), context=ctx)
    connect = connect or default_connect

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: A003 - the base class's name
            sys.stderr.write("[gate] " + (fmt % args) + "\n")

        def _refuse(self, code: int, why: str) -> None:
            ledger.refuse({"method": self.command, "path": self.path, "host": self.headers.get("Host"), "code": code,
                           "why": why, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            # the answer names the refusal by its code only, never the request's own text; the why is in the ledger
            body = json.dumps({"error": {"code": code, "message": REFUSALS.get(code, "refused by the run's gate")}}
                              ).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            self._forward(None)

        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("Content-Length") or 0)
            self._forward(self.rfile.read(n) if n else b"")

        def do_PUT(self):  # noqa: N802
            self._refuse(403, "method not allowed")

        do_DELETE = do_PATCH = do_PUT  # noqa: N815

        def do_CONNECT(self):  # noqa: N802
            self._refuse(403, "CONNECT is not allowed: this gate is not a forward proxy")

        def _forward(self, body: bytes | None) -> None:
            if not allowed(policy, self.command, self.path):
                return self._refuse(403, f"{self.command} {self.path.split('?', 1)[0]} is not on the allowlist")
            reserve = 0.0
            chat = self.path.split("?", 1)[0].endswith("/chat/completions")
            stream = False
            if chat:
                try:
                    doc = json.loads(body or b"{}")
                except ValueError:
                    return self._refuse(400, "the body is not JSON")
                if doc.get("model") != model:
                    return self._refuse(403, f"model {doc.get('model')!r} is not this run's ({model})")
                doc["usage"] = {"include": True}
                if effort:
                    # the run's reasoning level is the gate's, like its model: pi declares no reasoning model
                    # (entry.sh), so whatever it sent is replaced, and every request of the run thinks alike
                    doc["reasoning"] = {"effort": effort}
                note = None
                if deadline and minutes and isinstance(doc.get("messages"), list):
                    elapsed = time.time() - (float(deadline) - float(minutes) * 60.0)
                    note = clock_note(elapsed, float(minutes), result_path, warn_left)
                    doc["messages"] = with_note(doc["messages"], note)
                stream = bool(doc.get("stream"))
                if stream:
                    doc["stream_options"] = {**(doc.get("stream_options") or {}), "include_usage": True}
                body = json.dumps(doc).encode()
                reserve = reserve_usd(len(body), doc.get("max_tokens") or doc.get("max_completion_tokens"), price,
                                      context_tokens)
                if not ledger.admit(reserve):
                    return self._refuse(402, f"the run's budget of {ledger.budget:.2f} USD would be passed "
                                             f"(spent {ledger.spent:.4f}, this request up to {reserve:.4f})")
            headers = {"Authorization": f"Bearer {key}", "Accept": self.headers.get("Accept", "*/*"),
                       "HTTP-Referer": "https://ginnung.tech", "X-Title": "lite-step factortest agent run"}
            if body is not None:
                headers["Content-Type"] = "application/json"
                headers["Content-Length"] = str(len(body))
            t0 = time.monotonic()
            status, gen, usage = 502, None, None
            try:
                conn = connect()
                conn.request(self.command, self.path, body=body, headers=headers)
                resp = conn.getresponse()
                status = resp.status
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() in ("content-type", "cache-control", "x-request-id"):
                        self.send_header(k, v)
                if stream and resp.status == 200:
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    lines, buf = [], b""
                    while True:
                        chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                        if not chunk:
                            break
                        buf += chunk
                        *done, buf = buf.split(b"\n")
                        lines.extend(done)
                        self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                        self.wfile.flush()
                    lines.append(buf)
                    self.wfile.write(b"0\r\n\r\n")
                    usage, gen = sse_usage(lines)
                else:
                    data = resp.read()
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    if chat:
                        try:
                            doc = json.loads(data)
                            usage, gen = doc.get("usage"), doc.get("id")
                        except ValueError:
                            pass
                conn.close()
            except Exception as e:  # noqa: BLE001 - every upstream failure is answered and recorded
                ledger.refuse({"method": self.command, "path": self.path, "code": 502, "why": f"upstream: {e}"})
                try:
                    self.send_response(502)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                except OSError:
                    pass
            finally:
                if chat:
                    rec = usage_record(usage, gen, model, status, time.monotonic() - t0)
                    if note:
                        rec["clockNote"] = note.split("]", 1)[1].split(".", 1)[0].strip()
                    ledger.settle(reserve, rec)

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, required=True,
                    help="JSON: model, price {prompt, completion} USD per token, budgetUsd, port, ledgerDir; "
                         "for the clock: deadlineEpoch, minutes, resultPath, warnMinutesLeft")
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    key = os.environ.pop("OPENROUTER_API_KEY", "")
    if not key:
        print("[gate] OPENROUTER_API_KEY is not set in the gate's environment", file=sys.stderr)
        return 2
    policy = load_policy(Path(cfg["policy"]) if cfg.get("policy") else None)
    ledger = Ledger(Path(cfg["ledgerDir"]), cfg["budgetUsd"])
    # all interfaces of the gate's own container: the run's internal network, where only the agent is; plain HTTP
    # there, TLS to the upstream
    srv = ThreadingHTTPServer(("0.0.0.0", int(cfg.get("port", 8080))),  # NOSONAR - the run's internal network
                              make_handler(cfg, policy, ledger, key))
    print(f"[gate] {cfg['model']} -> https://{policy['upstream']} {policy['paths']}, budget {ledger.budget} USD "
          f"(spent {ledger.spent:.4f})", file=sys.stderr, flush=True)
    srv.serve_forever()  # NOSONAR - plain HTTP on the run's internal network only; TLS to the upstream
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
