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


def test_reserve_holds_the_prompt_to_the_models_context(tmp_path):
    """A session full of pictures: 43 M characters of body (base64 counted as text) is 10.8 M tokens, more than any
    request can hold; the reserve takes the model's context instead, and a run under budget is not refused."""
    price = {"prompt": 1e-7, "completion": 2e-7}
    assert G.reserve_usd(43_000_000, 1000, price) > 1.0  # uncapped: past a 1 USD budget
    capped = G.reserve_usd(43_000_000, 1000, price, 1_048_576)
    assert capped == pytest.approx(1_048_576 * 1e-7 + 1000 * 2e-7)
    assert G.reserve_usd(4000, 1000, price, 1_048_576) == G.reserve_usd(4000, 1000, price)  # small: unchanged
    led = G.Ledger(tmp_path, 1.0)
    led.settle(0.0, {"costUsd": 0.0545})
    assert led.admit(capped)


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


# ── the run's clock, as the gate tells it ────────────────────────────────────


def test_clock_note_counts_then_nudges_then_orders_the_write():
    early = G.clock_note(5 * 60, 45, "handoff/L1/result.json")
    assert early.startswith("[run clock] 5 of 45 minutes used, 40 left.") and "result.json" not in early
    half = G.clock_note(23 * 60, 45, "handoff/L1/result.json")
    assert "If handoff/L1/result.json is not written yet" in half and "Stop exploring" not in half
    late = G.clock_note(35 * 60, 45, "handoff/L1/result.json")
    assert "10 left" in late and "Stop exploring now: write handoff/L1/result.json" in late
    assert "0 left" in G.clock_note(50 * 60, 45, "r.json")      # past the wall: never negative


def test_with_note_adds_to_the_last_user_message_or_appends_one():
    tool_last = [{"role": "user", "content": "go"}, {"role": "tool", "tool_call_id": "a", "content": "x"}]
    out = G.with_note(tool_last, "N")
    assert out[-1] == {"role": "user", "content": "N"} and len(tool_last) == 2   # the input is not changed
    assert G.with_note([{"role": "user", "content": "go"}], "N") == [{"role": "user", "content": "go\n\nN"}]
    pic = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:"}}]}]
    assert G.with_note(pic, "N")[-1]["content"][-1] == {"type": "text", "text": "N"}
    assert G.with_note([], "N") == [{"role": "user", "content": "N"}]


def test_gate_tells_the_clock_only_when_the_run_has_one(tmp_path):
    up = _serve(_Upstream)
    pol = G.load_policy()
    base = {"model": "qwen/qwen4-35b-a3b", "price": {"prompt": 1e-8, "completion": 1e-8}}
    timed = {**base, "minutes": 45, "deadlineEpoch": time.time() + 8 * 60, "resultPath": "handoff/L1/result.json"}
    gates = [_serve(G.make_handler(c, pol, G.Ledger(tmp_path / str(i), 1.0), "k",
                                   connect=lambda: http.client.HTTPConnection("127.0.0.1", up.server_port)))
             for i, c in enumerate((base, timed))]
    try:
        for g in gates:
            c = http.client.HTTPConnection("127.0.0.1", g.server_port, timeout=10)
            c.request("POST", "/api/v1/chat/completions", headers={"Content-Type": "application/json"},
                      body=json.dumps({"model": "qwen/qwen4-35b-a3b", "messages": [{"role": "user", "content": "go"}]}))
            r = c.getresponse()
            assert r.status == 200
            r.read()
        led = tmp_path / "1" / "ledger.jsonl"
        for _ in range(100):                                      # the gate settles just after it answers
            if led.is_file():
                break
            time.sleep(0.02)
        untimed_sent, timed_sent = _Upstream.seen[-2:]
        assert untimed_sent["body"]["messages"] == [{"role": "user", "content": "go"}]
        note = timed_sent["body"]["messages"][-1]["content"]
        assert "37 of 45 minutes used, 8 left" in note and "Stop exploring now" in note
        rec = json.loads(led.read_text().splitlines()[-1])
        assert rec["clockNote"] == "37 of 45 minutes used, 8 left"
    finally:
        for g in gates:
            g.shutdown()
        up.shutdown()


def test_gate_config_carries_the_clock_for_a_level_run_only():
    from tools.factortest.agent import run as R
    m = {"id": "q/m", "priceUsdPerToken": {"prompt": 1e-7, "completion": 1e-7}, "contextTokens": 262144}
    assert "deadlineEpoch" not in R.gate_config(m, 1.0)
    assert R.gate_config(m, 1.0)["contextTokens"] == 262144  # the reserve's cap on a prompt
    cfg = R.gate_config(m, 1.0, level="L1", minutes=45, deadline_epoch=1000.0)
    assert cfg["resultPath"] == "handoff/L1/result.json" and cfg["minutes"] == 45 and cfg["warnMinutesLeft"] == 10


def test_gate_sets_the_models_reasoning_level_on_every_request(tmp_path):
    """A run at reasoningEffort medium thinks at medium on every call, whatever pi sent; a model without one is
    sent as pi sent it (the provider's default)."""
    up = _serve(_Upstream)
    pol = G.load_policy()
    base = {"model": "google/gemini-helium", "price": {"prompt": 1e-8, "completion": 1e-8}}
    gates = [_serve(G.make_handler(c, pol, G.Ledger(tmp_path / str(i), 1.0), "k",
                                   connect=lambda: http.client.HTTPConnection("127.0.0.1", up.server_port)))
             for i, c in enumerate((base, {**base, "reasoningEffort": "medium"}))]
    try:
        sent = []
        for g in gates:
            c = http.client.HTTPConnection("127.0.0.1", g.server_port, timeout=10)
            c.request("POST", "/api/v1/chat/completions", headers={"Content-Type": "application/json"},
                      body=json.dumps({"model": "google/gemini-helium", "messages": [],
                                       "reasoning": {"effort": "high"}}))
            r = c.getresponse()
            assert r.status == 200
            r.read()
            sent.append(_Upstream.seen[-1]["body"])
        assert sent[0]["reasoning"] == {"effort": "high"}        # no level of the run's: left as sent
        assert sent[1]["reasoning"] == {"effort": "medium"}      # the run's level replaces pi's
    finally:
        for g in gates:
            g.shutdown()
        up.shutdown()


def test_gate_config_carries_a_models_reasoning_level():
    from tools.factortest.agent import run as R
    m = {"id": "g/h", "priceUsdPerToken": {"prompt": 1e-7, "completion": 1e-7}, "contextTokens": 1000}
    assert "reasoningEffort" not in R.gate_config(m, 1.0)
    assert R.gate_config({**m, "reasoningEffort": "medium"}, 1.0)["reasoningEffort"] == "medium"


def test_models_json_refuses_a_reasoning_level_openrouter_does_not_have():
    doc = json.loads(P.MODELS.read_text(encoding="utf-8"))
    m = doc["models"][0]
    assert not P.validate_models({"models": [{**m, "reasoningEffort": "medium"}]})
    for bad in ("Medium", "max", "", None, 2):
        assert P.validate_models({"models": [{**m, "reasoningEffort": bad}]}), bad


# ── the image: built from this checkout's harness ────────────────────────────


def test_an_image_from_other_harness_files_is_refused():
    from tools.factortest.agent import run as R
    assert R.image_mismatch("abc", "abc") is None
    why = R.image_mismatch("old", "new")
    assert "harness old" in why and "build.sh" in why
    assert "no harness.digest label" in R.image_mismatch(None, "new")   # built before the label existed


def test_harness_digest_follows_the_files_and_not_their_line_ends(tmp_path):
    from tools.factortest.agent import harness_digest as HD
    for rel in HD.FILES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"a\nb\n")
    d = HD.digest(tmp_path)
    (tmp_path / "gate.py").write_bytes(b"a\r\nb\r\n")            # a Windows checkout of the same file
    assert HD.digest(tmp_path) == d
    (tmp_path / "image/check_result.py").write_bytes(b"a\nc\n")   # a changed result check
    assert HD.digest(tmp_path) != d
    assert len(HD.digest()) == 16                                      # this checkout's files are all there


def test_sse_usage_reads_the_last_chunk_with_a_usage():
    lines = [b'data: {"id":"gen-9","choices":[]}', b'data: {"id":"gen-9","usage":{"cost":0.01}}', b"data: [DONE]"]
    assert G.sse_usage(lines) == ({"cost": 0.01}, "gen-9")


# ── models.json ──────────────────────────────────────────────────────────────


def test_the_shipped_models_are_small_vision_and_tools():
    models = P.load_models()
    assert len(models) == 7 and "google/gemma-4-26b-a4b-it" not in models
    assert models["google/gemini-helium"]["reasoningEffort"] == "medium"
    assert models["deepseek/deepseek-v4.1-flash-1214"]["check"]["pass"]
    # retired upstream 2026-12-16 (OpenRouter 400): dropped, with why
    assert "meta/muse-spark-1.3-contributor" not in models
    assert P.cheapest(models) == "qwen/qwen4-35b-a3b"


def test_models_json_refuses_a_model_without_pictures_weights_or_price():
    doc = json.loads(P.MODELS.read_text(encoding="utf-8"))
    m = doc["models"][0]
    for broken in ({**m, "input": ["text"]}, {**m, "huggingFace": None}, {**m, "tools": False},
                   {**m, "priceUsdPerToken": {"prompt": 0, "completion": 1e-7}}, {**m, "id": "no-vendor"}):
        assert P.validate_models({"models": [broken]}), broken
    assert P.validate_models({"models": [m, m]})                # the same id twice
    # closed weights stand in for a Hugging Face id (a contributor tier: Lite-STEP is MIT)
    closed = {k: v for k, v in m.items() if k != "huggingFace"} | {"id": "meta/some-closed-model", "weights": "closed"}
    assert not P.validate_models({"models": [closed]}), closed


def test_a_closed_model_says_so_instead_of_a_hugging_face_id():
    doc = json.loads(P.MODELS.read_text(encoding="utf-8"))
    m = {k: v for k, v in doc["models"][0].items() if k != "huggingFace"}
    assert not P.validate_models({"models": [{**m, "weights": "closed"}]})
    assert P.validate_models({"models": [m]})                                   # neither
    assert P.validate_models({"models": [{**doc["models"][0], "weights": "closed"}]})  # both
    assert P.validate_models({"models": [{**m, "weights": "open"}]})            # a value it does not know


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


# ── where a run's time went ──────────────────────────────────────────────────


def _ledger(rd, secs):
    (rd / "gate").mkdir(parents=True, exist_ok=True)
    (rd / "gate" / "ledger.jsonl").write_text("".join(json.dumps({"seconds": s}) + "\n" for s in secs))


def test_tee_keeps_the_transcript_and_times_tool_calls_but_not_message_updates(tmp_path):
    import io

    from tools.factortest.agent import run as R
    lines = ["[run] network {}\n", "[run] pi start 2026-12-13T17:57:07Z\n", '{"type":"message_update"}\n',
             '{"type":"tool_execution_start","toolCallId":"a","toolName":"bash","args":{"command":"lite-step datum render"}}\n',
             '{"type":"tool_execution_end","toolCallId":"a","toolName":"bash"}\n']
    R._tee_transcript(io.StringIO("".join(lines)), tmp_path, time.monotonic())
    assert (tmp_path / "transcript.jsonl").read_text() == "".join(lines)
    tl = [json.loads(x) for x in (tmp_path / "timeline.jsonl").read_text().splitlines()]
    assert [e["type"] for e in tl] == ["run:network", "run:pi", "tool_execution_start", "tool_execution_end"]
    assert tl[2]["datum"] is True and tl[2]["tool"] == "bash" and tl[3]["call"] == "a"


def test_timings_split_the_wall_into_startup_model_tools_and_rest(tmp_path):
    from tools.factortest.agent import run as R
    tl = [{"t": 10.0, "type": "run:pi"},
          {"t": 20.0, "type": "tool_execution_start", "call": "a", "tool": "bash", "datum": True},
          {"t": 50.0, "type": "tool_execution_end", "call": "a", "tool": "bash"},
          {"t": 60.0, "type": "tool_execution_start", "call": "b", "tool": "read"},
          {"t": 65.0, "type": "tool_execution_end", "call": "b", "tool": "read"},
          {"t": 70.0, "type": "tool_execution_start", "call": "c", "tool": "bash"}]   # never ended: not counted
    (tmp_path / "timeline.jsonl").write_text("".join(json.dumps(e) + "\n" for e in tl))
    _ledger(tmp_path, [40.0, 20.5])
    t = R.timings(tmp_path, {"wallS": 200.0, "firstResultS": 120.0})
    assert t["approx"] is False and t["startupS"] == 10.0 and t["modelWaitS"] == 60.5 and t["requests"] == 2
    assert t["toolS"] == 35.0 and t["datumToolS"] == 30.0 and t["toolByName"] == {"bash": 30.0, "read": 5.0}
    assert t["restS"] == 200.0 - 10.0 - 60.5 - 35.0 and t["firstResultS"] == 120.0


def test_timings_of_a_run_without_a_timeline_are_marked_approx(tmp_path):
    from tools.factortest.agent import run as R
    _ledger(tmp_path, [30.0])
    (tmp_path / "transcript.jsonl").write_text("[run] pi start 2026-12-13T17:57:07Z\n")
    began = 1797184610.0                                        # 2026-12-13T17:56:50Z
    t = R.timings(tmp_path, {"wallS": 100.0, "containersStartedAt": began})
    assert t["approx"] is True and t["toolS"] is None and t["startupS"] == 17.0
    assert t["restS"] == 100.0 - 17.0 - 30.0


# ── the result check the agent runs ──────────────────────────────────────────


def _check_result_module(monkeypatch):
    """The check the agent runs: ``tools.results.contract.check`` (what the container's check_result.py calls)."""
    from types import SimpleNamespace

    from tools.results import contract
    return SimpleNamespace(problems=contract.check)


FIX = Path(__file__).resolve().parent / "fixtures" / "factortest-result"


def test_check_result_takes_the_contracts_own_example(monkeypatch):
    cr = _check_result_module(monkeypatch)
    assert cr.problems(json.loads((FIX / "result_boxes.json").read_text(encoding="utf-8"))) == []


def test_check_result_refuses_a_point_called_corners_and_a_kind_off_the_list(monkeypatch):
    cr = _check_result_module(monkeypatch)
    doc = json.loads((FIX / "result_boxes.json").read_text(encoding="utf-8"))
    doc["shape"]["A0.corners"] = {"value": [1.0, 2.0, 0.0], "covariance": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
    doc["families"][0]["kind"] = "gauge"
    errs = cr.problems(doc)
    assert any(e.startswith("families[0].kind") for e in errs)
    assert any(e.startswith("shape.A0.corners.value: one box's 8 corners") for e in errs)


def test_check_result_refuses_a_tubes_single_radius_as_the_scorer_does(monkeypatch):
    """A tube's radius is one number per centreline point (score.score_tube); the check said "1 number" for every
    radius, so an L5 run on Muse Spark (2026-12-16) passed the check and was refused by the scorer."""
    import numpy as np

    cr = _check_result_module(monkeypatch)
    doc = json.loads((FIX / "result_boxes.json").read_text(encoding="utf-8"))
    line = [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 2.0, 0.0], [15.0, 0.0, 0.0]]
    doc["shape"]["serpent.centreline"] = {"value": line, "covariance": np.eye(12).tolist()}
    doc["shape"]["serpent.radius"] = {"value": 1.0, "covariance": [[0.25]]}
    errs = cr.problems(doc)
    assert any(e.startswith("shape.serpent.radius.value: a tube's radius is one number per centreline point (4)")
               for e in errs), errs
    doc["shape"]["serpent.radius"] = {"value": [1.0, 1.1, 1.0, 0.9], "covariance": (0.25 * np.eye(4)).tolist()}
    assert not [e for e in cr.problems(doc) if "serpent" in e]


def test_the_clock_note_names_the_check():
    assert "python /opt/harness/check_result.py handoff/L1/result.json" in G.clock_note(36 * 60, 45,
                                                                                       "handoff/L1/result.json")


# -- baselines: the paired bootstrap, the ratchet, the oracle floor (agent/compare.py) ------------------------------

def _row(model, seed, pos, honesty=1.0, scored=True, **more):
    return {"model": model, "seed": seed, "scored": scored, "cameraPositionRmseM": pos, "honestyRms": honesty, **more}


def test_the_paired_bootstrap_names_better_worse_and_unresolved():
    from tools.factortest.agent import compare as C
    old = {3: [1.0, 1.1, 0.9], 4: [2.0, 2.1, 1.9]}
    assert C.paired_bootstrap(old, {3: [0.5, 0.55, 0.45], 4: [1.0, 1.05, 0.95]})["verdict"] == "better"
    assert C.paired_bootstrap(old, {3: [1.5, 1.6, 1.4], 4: [2.6, 2.5, 2.7]})["verdict"] == "worse"
    noisy = C.paired_bootstrap(old, {3: [0.2, 1.9, 1.0], 4: [1.0, 3.0, 2.0]})
    assert noisy["verdict"] == "unresolved" and noisy["low"] < 0 < noisy["high"]
    assert C.paired_bootstrap(old, {5: [0.1]})["why"] == "no shared seed", "no seed in common: nothing to pair"
    assert C.paired_bootstrap({}, {4: [0.1]})["why"] == "the earlier suite has no scored run with this figure"
    assert C.paired_bootstrap(old, {})["why"] == "this suite has no scored run with this figure"


def test_honesty_is_judged_by_its_distance_from_one():
    from tools.factortest.agent import compare as C
    assert C.badness("honesty", 1.0) == 0.0 and C.badness("honesty", 2.0) == pytest.approx(C.badness("honesty", 0.5))
    assert C.badness("size", -0.3) == 0.3 and C.badness("error", None) is None


def test_the_ratchet_fails_a_suite_worse_than_the_previous_best(tmp_path):
    from tools.factortest.agent import compare as C
    for name, pos in (("L5-old-good", [0.10, 0.11, 0.09]), ("L5-old-bad", [0.9, 1.0, 1.1])):
        (tmp_path / name).mkdir()
        (tmp_path / name / "summary.json").write_text(json.dumps(
            {"suite": name, "level": "L5", "runs": [_row("m", 4, p) for p in pos]}), encoding="utf-8")
    assert C.previous_best(tmp_path, "L5", "m", 4)[0] == "L5-old-good"
    worse = C.ratchet([_row("m", 4, p) for p in (0.5, 0.55, 0.45)], tmp_path, "L5", ["m"], "L5-new")
    assert worse["m"]["against"] == {4: "L5-old-good"} and "cameraPositionRmseM" in worse["m"]["failed"]
    same = C.ratchet([_row("m", 4, p) for p in (0.10, 0.11, 0.09)], tmp_path, "L5", ["m"], "L5-new")
    assert same["m"]["failed"] == []
    assert C.ratchet([_row("x", 4, 0.1)], tmp_path, "L5", ["x"], "L5-new")["x"]["why"].startswith("no earlier suite")


def test_a_runs_surface_error_is_divided_by_the_oracles(tmp_path):
    from tools.factortest.agent import compare as C
    rows = [_row("m", 4, 0.1, surfaceModelToTruthMedianM=0.30, surfaceTruthToModelMedianM=0.2), _row("m", 5, 0.1)]
    C.over_oracle(rows, {4: {"built": True, "modelToTruthMedianM": 0.1, "truthToModelMedianM": 0.1},
                         5: {"built": False, "why": "no tube"}})
    assert rows[0]["surfaceModelToTruthMedianMOverOracle"] == pytest.approx(3.0)
    assert rows[0]["surfaceTruthToModelMedianMOverOracle"] == pytest.approx(2.0)
    assert "surfaceModelToTruthMedianMOverOracle" not in rows[1], "no floor, no ratio"
    scene = tmp_path / "set"
    scene.mkdir()
    (scene / "scene.json").write_text(json.dumps({"spec": {"level": "L1"}, "seed": 4}), encoding="utf-8")
    assert C.oracle_floor("L1", 4, scene, "0" * 40, cache=tmp_path / "cache") == {
        "built": False, "why": "L1: the oracle is built for tube levels only so far (no tube in the scene)"}
    # as a real box level's scene.json has it (L1 seeds 4-6, 2026-12-16): the key there, its value null
    (scene / "scene.json").write_text(json.dumps({"spec": {"level": "L1"}, "seed": 4, "tube": None}), encoding="utf-8")
    assert C.oracle_floor("L1", 4, scene, "0" * 40, cache=tmp_path / "cache")["built"] is False


def test_a_suite_summary_carries_the_floor_the_ratchet_and_the_comparison(tmp_path):
    from tools.factortest.agent import suite as S
    man = {"suite": "L5-new", "level": "L5", "commit": "c" * 40, "models": ["m"], "seeds": [4], "runsPerSeed": 2,
           "budget": {"runUsd": 1, "runMinutes": 45, "suiteUsd": 10}}
    recs = [{"runId": f"r{i}", "model": "m", "seed": 4, "stopReason": "done", "wallS": 60, "costUsd": 0.1,
             "score": {"scored": True, "cameraPositionRmseM": p, "honestyRms": 1.1, "surfaceModelToTruthMedianM": 0.2}}
            for i, p in enumerate((0.2, 0.25))]
    old = {"suite": "L5-old", "level": "L5", "commit": "b" * 40, "runs": [_row("m", 4, p) for p in (0.1, 0.12)]}
    (tmp_path / "L5-old").mkdir()
    (tmp_path / "L5-old" / "summary.json").write_text(json.dumps(old), encoding="utf-8")
    s = S.summarize(man, recs, [], oracles={4: {"built": True, "modelToTruthMedianM": 0.1, "truthToModelMedianM": 0.1}},
                    history=tmp_path, compare_to=old)
    assert s["runs"][0]["surfaceModelToTruthMedianMOverOracle"] == pytest.approx(2.0)
    assert s["ratchet"]["m"]["against"] == {4: "L5-old"} and s["compare"]["with"] == "L5-old"
    md = S.summary_md(s, man)
    assert "Oracle floor" in md and "Against the previous best" in md and "Against L5-old" in md and "Not built yet" not in md


def test_t2_lens_is_taken_back_to_the_pinhole_corners(tmp_path):
    """T2: a sheet of markers through a known Brown-Conrady lens, detected with the evidence's lens, lands on the
    corners the pinhole picture has (to a fifth of a pixel at the frame's corners); detected without it, the outer
    corners are off by pixels, so the lens is not a no-op. The lens maps are exact inverses."""
    import cv2
    import numpy as np

    from tools.factorgraph import frontend
    from tools.factortest import noise as N

    spec = {"image": {"width": 1280, "height": 960, "fovY": 50}}
    K = np.asarray(N._K_of(spec), float)
    dist = N.coeffs(spec)
    assert N.distortion("T2", spec) == {"model": "brown-conrady", "coeffs": dist}
    assert N.distortion("T1", spec) is None
    px = np.array([[3.0, 2.0], [640.0, 480.0], [1277.0, 958.0]])
    assert np.abs(N.undistort_px(N._distort(px - 0.5, N._cv(K), dist) + 0.5, K, dist) - px).max() < 1e-9
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    sheet = np.full((960, 1280), 255, np.uint8)
    for k, (x, y) in enumerate([(160, 120), (1000, 120), (160, 700), (1000, 700), (580, 400)]):
        sheet[y:y + 140, x:x + 140] = cv2.aruco.generateImageMarker(d, k, 140)
    sheet = cv2.GaussianBlur(sheet, (0, 0), 1.0)   # band-limited, as a render is: a hard-edged sheet aliases on remap
    cv2.imwrite(str(tmp_path / "pin.png"), sheet)
    cv2.imwrite(str(tmp_path / "lens.png"), N.distort_image(sheet, K, dist))
    pin = frontend.detect(tmp_path / "pin.png", "DICT_4X4_50")
    raw = frontend.detect(tmp_path / "lens.png", "DICT_4X4_50")
    back = frontend.detect(tmp_path / "lens.png", "DICT_4X4_50", lens=(K, dist))
    assert set(pin) == set(raw) == set(back) == set(range(5))
    assert max(np.abs(raw[m] - pin[m]).max() for m in pin) > 5.0
    assert max(np.abs(back[m] - pin[m]).max() for m in pin) < 0.2


def test_t3_exposes_each_photo_in_linear_light_and_the_corners_hold(tmp_path):
    """T3: each photo is off by its own drawn stops, in linear light (white clips, mid-grey doubles at +1 stop).
    A darker photo leaves the corners where they were (the front-end reads edges halfway between its dark and light
    levels, whatever they are); a stop over, the light surround clips and the corners move about 0.17 px, over twice
    the front-end's stated 0.07 px: the dishonesty T3's runs are there to score."""
    import cv2
    import numpy as np

    from tools.factorgraph import frontend
    from tools.factortest import noise as N

    spec = {"t3": {"evSigma": 0.7}}
    evs = [N.exposure_ev(spec, 5, i) for i in range(400)]
    assert evs == [N.exposure_ev(spec, 5, i) for i in range(400)]
    assert abs(np.std(evs) - 0.7) < 0.08
    grey = np.full((2, 2, 3), 118, np.uint8)            # sRGB 118 is about 18 % in linear light
    assert (N.expose(grey, 0.0) == grey).all()
    up = N.expose(grey, 1.0)[0, 0, 0] / 255.0
    lin = ((up + 0.055) / 1.055) ** 2.4
    assert abs(lin - 2 * ((118 / 255 + 0.055) / 1.055) ** 2.4) < 0.01
    assert (N.expose(np.full((1, 1, 3), 250, np.uint8), 2.0) == 255).all()
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    sheet = np.full((480, 640), 200, np.uint8)
    sheet[100:260, 200:360] = cv2.aruco.generateImageMarker(d, 3, 160)
    sheet = cv2.GaussianBlur(sheet, (0, 0), 1.0)
    got = {}
    for ev in (-1.0, 0.0, 1.0):
        cv2.imwrite(str(tmp_path / f"e{ev}.png"), N.expose(np.dstack([sheet] * 3), ev))
        got[ev] = frontend.detect(tmp_path / f"e{ev}.png", "DICT_4X4_50")[3]
    assert np.abs(got[-1.0] - got[0.0]).max() < 0.01
    assert 0.1 < np.abs(got[1.0] - got[0.0]).max() < 0.3


def test_an_agent_run_gets_the_photos_at_the_tier_its_truth_set_was_handed_over_at(tmp_path, monkeypatch):
    """A kept truth set with noise.json T1: the agent's handoff photos are the noisy ones, made outside the
    blind copy; without noise.json they are the clean renders (T0), as before."""
    import json
    import cv2
    import numpy as np
    from tools.factortest.agent import run as RUN

    truth = tmp_path / "truth"
    (truth / "renders").mkdir(parents=True)
    cv2.imwrite(str(truth / "renders" / "C1-s5-00.png"), np.full((24, 32, 3), 128, np.uint8))
    spec = {"level": "L1", "t1": {"pixelSigmaDN": 2.0, "jpegQuality": 85}}
    (truth / "scene.json").write_text(json.dumps({"spec": spec, "seed": 5}), encoding="utf-8")
    (truth / "cameras.json").write_text(json.dumps({"cameras": [{"image": "C1-s5-00.png"}]}), encoding="utf-8")
    work = tmp_path / "work"

    def make(w, ref):
        (w / ".git" / "info").mkdir(parents=True)
        return "abc1234"
    seen = {}

    def write_handoff(spec_, cams, seed, photos, out):
        seen["spec"] = spec_
        seen["photos"] = photos
        return {"photos": list(photos)}, []
    from tools.factortest import cli as CLI
    monkeypatch.setattr(RUN.BC, "make", make)
    monkeypatch.setattr(CLI, "write_handoff", write_handoff)
    monkeypatch.setattr(RUN.BRIEF, "brief", lambda level, ev: "brief")

    assert RUN.prepare(work, ref="HEAD", level="L1", truth_set=truth)["noise"] == "T0"
    assert seen["photos"]["C1-s5-00.png"] == truth / "renders" / "C1-s5-00.png"

    (truth / "noise.json").write_text(json.dumps({"tier": "T1"}), encoding="utf-8")
    import shutil
    shutil.rmtree(work)
    spec["tape"] = {"what": "the withheld tape"}
    (truth / "scene.json").write_text(json.dumps({"spec": spec, "seed": 5}), encoding="utf-8")
    assert RUN.prepare(work, ref="HEAD", level="L1", truth_set=truth, without_tape=True)["noise"] == "T1"
    assert "tape" not in seen["spec"]
    assert "tape" in json.loads((truth / "scene.json").read_text())["spec"]
    got = Path(seen["photos"]["C1-s5-00.png"])
    assert got.suffix == ".jpg" and truth not in got.parents and work not in got.parents
    assert np.abs(cv2.imread(str(got)).astype(int) - 128).max() > 0, "T1 adds sensor noise"


def test_a_run_whose_model_never_answered_is_not_finished(tmp_path):
    """The gate's ledger rows as a provider's model_not_found left them (L3, 2026-12-16): every call 404, pi ended
    cleanly, no tool call. That is ``model unavailable``; one answered call among failures is a run that worked."""
    import json
    from tools.factortest.agent import plan as P
    from tools.factortest.agent import run as RUN
    row = {"id": None, "model": "meta/muse-spark-1.3-contributor", "status": 404, "seconds": 0.224,
           "costUsd": None, "usageMissing": True, "spentUsd": 0.0}
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text("\n".join(json.dumps(row) for _ in range(3)) + "\n", encoding="utf-8")
    assert RUN.model_answered(ledger) == {"ok": 0, "failed": {"404": 3}}
    with open(ledger, "a", encoding="utf-8") as f:
        f.write(json.dumps({**row, "status": 200, "costUsd": 0.001}) + "\n")
    assert RUN.model_answered(ledger) == {"ok": 1, "failed": {"404": 3}}
    assert RUN.model_answered(tmp_path / "none.jsonl") == {"ok": 0, "failed": {}}
    assert "model unavailable" in P.STOP_REASONS


def test_the_containers_check_runs_the_copys_own_result_check(monkeypatch, capsys):
    """check_result.py in the image is a wrapper over the blind copy's ``tools.results`` (at /work there; the
    repository here): it prints the scorer's reasons and exits 1, or "ok" and 0."""
    import importlib.util
    import shutil
    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root)
    path = root / "tools" / "factortest" / "agent" / "image" / "check_result.py"
    spec = importlib.util.spec_from_file_location("check_result_wrapper", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main([str(FIX / "result_boxes.json")]) == 0 and capsys.readouterr().out.strip() == "ok"
    bad = json.loads((FIX / "result_boxes.json").read_text(encoding="utf-8"))
    bad["status"] = "candidate"
    tmp = root / ".pytest-check-result"
    tmp.mkdir(exist_ok=True)
    try:
        (tmp / "r.json").write_text(json.dumps(bad), encoding="utf-8")
        assert mod.main([str(tmp / "r.json")]) == 1
        assert "the scorer refuses this file" in capsys.readouterr().out
    finally:
        shutil.rmtree(tmp)


def test_a_brief_with_no_tape_in_its_handoff_names_no_tape():
    """Seed 5 rerun with the tape taken away (2026-12-16): nothing in the brief may say there is one."""
    from tools.factortest.agent import brief as B
    photos = {"photos": [], "where": {}, "when": {}}
    assert "tape" in B.brief("L1", {**photos, "tape": {"lengthM": 8.0, "sigmaM": 0.01}}).lower()
    assert "tape" not in B.brief("L1", photos).lower()


def test_metric_version_blocks_legacy_comparisons(tmp_path):
    from tools.factortest.agent import compare
    from tools.factortest.score import METRIC_VERSION

    old = {"model": "m", "seed": 1, "scored": True, compare.HEADLINE: 0.1}
    new = dict(old, metricVersion=METRIC_VERSION)
    with pytest.raises(ValueError, match="metric versions"):
        compare.compare_rows([new], [old], ["m"])
    with pytest.raises(ValueError, match="metric versions"):
        compare.ratchet([old, new], tmp_path, "L1", ["m"], "current")
    folder = tmp_path / "L1-old"
    folder.mkdir()
    (folder / "summary.json").write_text(json.dumps({"suite": "L1-old", "level": "L1", "runs": [old]}))
    assert compare.previous_best(tmp_path, "L1", "m", 1) is not None
    assert compare.ratchet([new], tmp_path, "L1", ["m"], "current")["m"]["against"] == {}


def test_a_models_check_can_afford_its_first_answer():
    """The gate holds a request's longest answer before sending it; a check budget below that refuses every call."""
    from tools.factortest.agent import check as C
    from tools.factortest.agent import gate as G
    models = P.load_models()
    for mid, m in models.items():
        hold = G.reserve_usd(2000, min(m["maxOutputTokens"], 32768), m["priceUsdPerToken"], m["contextTokens"])
        assert C.check_budget(m) > 2 * hold, mid
    assert C.check_budget(models["qwen/qwen4-35b-a3b"]) == 0.05        # a cheap model keeps the flat budget
