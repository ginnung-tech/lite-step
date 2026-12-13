"""The agent-run harness's pure parts (tools/factortest/agent; README "Agent runs"): the suite's dollar cap, the
two-at-a-time scheduler, the manifest, the gate's allowlist and budget, models.json, the brief."""
from __future__ import annotations

import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tools.factortest.agent import brief as B
from tools.factortest.agent import gate as G
from tools.factortest.agent import plan as P

# ── the suite's budget ───────────────────────────────────────────────────────


def test_budget_holds_runs_until_the_cap_and_never_past_it():
    b = P.Budget(5.0)
    held = [b.try_hold(f"r{i}", 1.0) for i in range(6)]
    assert held == [True] * 5 + [False]
    b.release("r0", 0.25)                       # spent 0.25, four runs still hold 4.0
    assert b.try_hold("r5", 1.0) is False       # 0.25 + 4 + 1 > 5
    assert b.try_hold("r6", 0.75) is True       # 0.25 + 4 + 0.75 = 5
    assert abs(b.left) < 1e-9


def test_a_run_of_unknown_cost_counts_its_whole_budget():
    b = P.Budget(2.0)
    assert b.try_hold("a", 1.0)
    b.release("a", None)
    assert b.spent == 1.0


@pytest.mark.parametrize("cap", [0.0, -1.0, 10.01, 50.0])
def test_a_suite_budget_above_ten_dollars_is_refused(cap):
    with pytest.raises(P.PlanError):
        P.Budget(cap)


# ── the scheduler ────────────────────────────────────────────────────────────


def _runs(n, budget=1.0):
    return [{"id": f"r{i}", "budgetUsd": budget} for i in range(n)]


def test_scheduler_runs_at_most_two_at_a_time():
    live, peak, lock = [0], [0], threading.Lock()

    def execute(r):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.05)
        with lock:
            live[0] -= 1
        return {"runId": r["id"], "costUsd": 0.1}
    out = P.schedule(_runs(6), execute, P.Budget(10.0))
    assert peak[0] == 2
    assert all(o.started for o in out)
    assert [o.run_id for o in out] == [f"r{i}" for i in range(6)]


def test_scheduler_refuses_more_than_two():
    with pytest.raises(P.PlanError):
        P.schedule(_runs(1), lambda r: {}, P.Budget(1.0), max_parallel=3)


def test_scheduler_skips_runs_the_budget_cannot_hold():
    # each run costs its whole budget: 3 of 1 USD fit a 3.5 USD suite, the 4th and 5th do not
    out = P.schedule(_runs(5), lambda r: {"runId": r["id"], "costUsd": 1.0}, P.Budget(3.5))
    assert [o.started for o in out] == [True, True, True, False, False]
    assert all("cannot hold" in o.skipped for o in out[3:])


def test_scheduler_waits_for_a_run_to_end_before_starting_one_the_budget_frees():
    # a 2 USD suite holds two 1 USD runs; the third starts once a cheap run gives back what it did not spend
    starts = []

    def execute(r):
        starts.append(r["id"])
        time.sleep(0.02)
        return {"runId": r["id"], "costUsd": 0.1}
    out = P.schedule(_runs(3), execute, P.Budget(2.0))
    assert all(o.started for o in out) and starts[-1] == "r2"


def test_a_run_that_raises_is_a_harness_error_and_frees_its_slot():
    def execute(r):
        if r["id"] == "r0":
            raise RuntimeError("docker went away")
        return {"runId": r["id"], "costUsd": 0.0}
    b = P.Budget(3.0)
    out = P.schedule(_runs(3), execute, b)
    assert out[0].record["stopReason"] == "harness error" and "docker went away" in out[0].record["error"]
    assert all(o.started for o in out)
    assert b.spent == 1.0                       # the failed run's whole budget, the others nothing


# ── the manifest ─────────────────────────────────────────────────────────────


def _manifest(**kw):
    args = dict(suite="L1-x", level="L1", seeds=[4], models=["qwen/qwen4-35b-a3b"], runs=5, ref="HEAD",
                commit="0" * 40, suite_budget=5.0, run_budget=1.0, run_minutes=45, image="ah-run:x",
                truth_sets={4: "L1-church-C1-s4"})
    args.update(kw)
    return P.manifest(**args)


def test_manifest_names_every_run_with_its_caps_and_truth():
    m = _manifest()
    assert [r["id"] for r in m["runs"]] == [f"L1-s4-qwen4-35b-a3b-r{k}" for k in range(1, 6)]
    assert all(r["budgetUsd"] == 1.0 and r["minutes"] == 45 and r["truthSet"] == "L1-church-C1-s4" for r in m["runs"])
    assert m["budget"]["maxParallel"] == 2 and m["budget"]["suiteCapUsd"] == 10.0
    assert P.validate_manifest(m) == []


@pytest.mark.parametrize("seeds", [[0], [2, 4], [1]])
def test_manifest_refuses_calibration_seeds(seeds):
    with pytest.raises(P.PlanError):
        _manifest(seeds=seeds, truth_sets={s: "x" for s in seeds})


def test_manifest_refuses_a_run_budget_above_the_suites():
    with pytest.raises(P.PlanError):
        _manifest(suite_budget=1.0, run_budget=2.0)


def test_validate_manifest_finds_what_was_changed_by_hand():
    m = _manifest()
    m["runs"].append(dict(m["runs"][0]))
    m["budget"]["suiteUsd"] = 12
    m["budget"]["maxParallel"] = 4
    errs = " ".join(P.validate_manifest(m))
    assert "twice" in errs and "above the cap" in errs and "at a time" in errs


# ── the gate: allowlist and budget ───────────────────────────────────────────


def test_the_shipped_policy_lets_through_openrouter_chat_only():
    pol = G.load_policy()
    assert pol["upstream"] == "openrouter.ai"
    assert G.allowed(pol, "POST", "/api/v1/chat/completions")
    assert G.allowed(pol, "GET", "/api/v1/models?x=1")
    for method, path in [("POST", "/api/v1/keys"), ("GET", "/api/v1/credits"), ("DELETE", "/api/v1/chat/completions"),
                         ("POST", "/api/v1/chat/completions/../../keys"), ("GET", "http://example.com/"),
                         ("GET", "//example.com/api/v1/models"), ("POST", "/api/v1/chat/completionsX")]:
        assert not G.allowed(pol, method, path), (method, path)


@pytest.mark.parametrize("bad", [{"upstream": "https://openrouter.ai", "paths": ["/a"], "methods": ["GET"]},
                                 {"upstream": "openrouter.ai", "paths": [], "methods": ["GET"]},
                                 {"upstream": "openrouter.ai", "paths": ["a"], "methods": ["GET"]},
                                 {"upstream": "openrouter.ai", "paths": ["/a"], "methods": ["CONNECT"]},
                                 {"upstream": "localhost", "paths": ["/a"], "methods": ["GET"]}])
def test_a_policy_that_does_not_hold_is_refused(tmp_path, bad):
    f = tmp_path / "p.json"
    f.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        G.load_policy(f)


def test_reserve_counts_the_body_and_the_answer():
    price = {"prompt": 1e-6, "completion": 2e-6}
    assert G.reserve_usd(4000, 1000, price) == pytest.approx(1000 * 1e-6 + 1000 * 2e-6)
    assert G.reserve_usd(0, None, price) == pytest.approx(G.DEFAULT_MAX_TOKENS * 2e-6)


def test_ledger_refuses_past_the_budget_and_writes_the_stop(tmp_path):
    led = G.Ledger(tmp_path, 1.0)
    assert led.admit(0.4)
    led.settle(0.4, {"costUsd": 0.7})
    assert not led.admit(0.4)                   # 0.7 + 0.4 > 1
    assert json.loads((tmp_path / "stop.json").read_text())["reason"] == "budget"
    assert G.Ledger(tmp_path, 1.0).spent == pytest.approx(0.7)   # read back after a restart


class _Upstream(BaseHTTPRequestHandler):
    """A stand-in for OpenRouter: echoes what it got, with a usage that costs 0.3 USD."""
    seen: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Upstream.seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        out = json.dumps({"id": "gen-1", "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.3}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def _serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_gate_end_to_end_key_model_allowlist_and_budget(tmp_path):
    up = _serve(_Upstream)
    pol = G.load_policy()
    led = G.Ledger(tmp_path, 1.0)
    cfg = {"model": "qwen/qwen4-35b-a3b", "price": {"prompt": 1e-8, "completion": 0.03}}  # a reserve near 0.3
    gate = _serve(G.make_handler(cfg, pol, led, "sk-test-key",
                                 connect=lambda: http.client.HTTPConnection("127.0.0.1", up.server_port)))

    def post(path, body, auth="Bearer dummy"):
        c = http.client.HTTPConnection("127.0.0.1", gate.server_port, timeout=10)
        c.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json",
                                                                 "Authorization": auth, "Host": "example.com"})
        r = c.getresponse()
        return r.status, r.read()
    try:
        ok = {"model": "qwen/qwen4-35b-a3b", "messages": [], "max_tokens": 10}
        assert post("/api/v1/chat/completions", ok)[0] == 200
        sent = _Upstream.seen[-1]
        assert sent["auth"] == "Bearer sk-test-key"            # the key is the gate's, never the caller's
        assert sent["body"]["usage"] == {"include": True}
        assert post("/api/v1/keys", ok)[0] == 403                # off the allowlist
        assert post("/api/v1/chat/completions", {**ok, "model": "openai/gpt-9"})[0] == 403   # another model
        for _ in range(2):
            post("/api/v1/chat/completions", ok)                 # 0.3 USD each: 0.9 spent
        status, body = post("/api/v1/chat/completions", ok)
        assert status == 402 and b"budget" in body               # a fourth would pass 1 USD
        assert (tmp_path / "stop.json").is_file()
        assert len(_Upstream.seen) == 3
        assert sum(json.loads(ln)["costUsd"] for ln in (tmp_path / "ledger.jsonl").read_text().splitlines()) \
            == pytest.approx(0.9)
        refused = [json.loads(ln)["code"] for ln in (tmp_path / "refused.jsonl").read_text().splitlines()]
        assert refused == [403, 403, 402]
    finally:
        gate.shutdown()
        up.shutdown()


def test_sse_usage_reads_the_last_chunk_with_a_usage():
    lines = [b'data: {"id":"gen-9","choices":[]}', b'data: {"id":"gen-9","usage":{"cost":0.01}}', b"data: [DONE]"]
    assert G.sse_usage(lines) == ({"cost": 0.01}, "gen-9")


# ── models.json ──────────────────────────────────────────────────────────────


def test_the_shipped_models_are_small_open_weight_vision_and_tools():
    models = P.load_models()
    assert len(models) == 5 and "google/gemma-4-26b-a4b-it" not in models
    assert P.cheapest(models) == "qwen/qwen4-35b-a3b"


def test_models_json_refuses_a_model_without_pictures_weights_or_price():
    doc = json.loads(P.MODELS.read_text(encoding="utf-8"))
    m = doc["models"][0]
    for broken in ({**m, "input": ["text"]}, {**m, "huggingFace": None}, {**m, "tools": False},
                   {**m, "priceUsdPerToken": {"prompt": 0, "completion": 1e-7}}, {**m, "id": "no-vendor"}):
        assert P.validate_models({"models": [broken]}), broken
    assert P.validate_models({"models": [m, m]})                # the same id twice


# ── the brief ────────────────────────────────────────────────────────────────


def test_the_brief_names_only_what_the_handoff_holds():
    l1 = B.brief("L1", {"photos": [], "tape": {}})
    assert "`tape`" in l1 and "`figure`" not in l1 and "`where`" not in l1
    l3 = B.brief("L3", {"photos": [], "figure": {}, "where": {}, "when": {}})
    assert "`figure`" in l3 and "`where`" in l3 and "`tape`" not in l3
    assert "handoff/L3/result.json" in l3 and "datum open" in l3
    with pytest.raises(ValueError):
        B.brief("L8", {})


def test_shim_marker_files_match_what_lite_step_reads():
    import importlib.util

    from tools.datum import locate
    path = Path(P.HERE) / "image" / "shim.py"
    spec = importlib.util.spec_from_file_location("ah_shim", path)
    shim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shim)
    assert set(shim.MARKERS) >= {m.removeprefix("tools/") for m in locate.SOURCE_MARKERS if m.startswith("tools/")}
    assert (path.parent / "Dockerfile").is_file()
