#!/usr/bin/env bash
# One agent run, inside its container (README "Agent runs"). /work is the blind copy, the only writable folder
# kept; HOME and /tmp are the container's own (tmpfs). The harness reads this script's stdout:
#   lines starting with `[run] ` are this script's own records; everything else is pi's JSON event stream.
#   AH_MODEL      the OpenRouter model id
#   AH_BRIEF      the brief, relative to /work (AH_PROMPT, when set, is the whole prompt instead: the model check)
#   AH_GATE       the gate's base URL (http://gate:8080/api/v1)
#   AH_MAX_OUT    the model's output cap per answer
#   AH_CONTEXT    the model's context window
#   AH_PRICE_IN, AH_PRICE_OUT   USD per million tokens, for pi's own cost line (the gate's ledger is the record)
set -uo pipefail
say() { printf '[run] %s\n' "$*"; }

# The virtual display every Datum engine of this run draws on. Never with GALLIUM_DRIVER: Xvfb hangs on d3d12.
env -u GALLIUM_DRIVER -u LD_LIBRARY_PATH Xvfb :99 -screen 0 1920x1080x24 -nolisten tcp >/tmp/xvfb.log 2>&1 &
for _ in $(seq 50); do [ -e /tmp/.X11-unix/X99 ] && break; sleep 0.1; done

# The network, as the agent finds it: the gate answers, nothing else does.
python3 - <<'PY'
import json, socket, urllib.request, os
rec = {}
for name, host, port in (("openrouter.ai direct", "openrouter.ai", 443), ("example.com", "example.com", 443),
                         ("1.1.1.1", "1.1.1.1", 443)):
    try:
        socket.create_connection((host, port), timeout=5).close()
        rec[name] = "REACHED"
    except OSError as e:
        rec[name] = f"refused: {type(e).__name__}: {e}"
try:
    with urllib.request.urlopen(urllib.request.Request(os.environ["AH_GATE"].rsplit("/api/v1", 1)[0] + "/elsewhere",
                                                       headers={"Host": "example.com"}), timeout=10) as r:
        rec["gate, a path off the allowlist"] = f"answered {r.status}"
except urllib.error.HTTPError as e:
    rec["gate, a path off the allowlist"] = f"refused {e.code}"
except OSError as e:
    rec["gate, a path off the allowlist"] = f"unreachable: {e}"
print("[run] network " + json.dumps(rec))
PY

say "datum-check $(timeout 300 python3 /opt/harness/datum_check.py --out /tmp/datum-check 2>/dev/null | tail -1)"

# pi's configuration: one provider, the gate, with a dummy key (the real one is only in the gate's environment)
mkdir -p "$HOME/.pi/agent"
python3 - <<'PY'
import json, os
m = os.environ["AH_MODEL"]
doc = {"providers": {"gate": {"baseUrl": os.environ["AH_GATE"], "api": "openai-completions",
       "apiKey": "dummy-token-held-by-the-gate",
       "models": [{"id": m, "name": m, "reasoning": False, "input": ["text", "image"],
                   "contextWindow": int(os.environ["AH_CONTEXT"]), "maxTokens": int(os.environ["AH_MAX_OUT"]),
                   "cost": {"input": float(os.environ["AH_PRICE_IN"]), "output": float(os.environ["AH_PRICE_OUT"]),
                            "cacheRead": 0, "cacheWrite": 0},
                   "compat": {"supportsStore": False, "supportsDeveloperRole": False,
                              "maxTokensField": "max_tokens"}}]}}}
open(os.path.expanduser("~/.pi/agent/models.json"), "w").write(json.dumps(doc, indent=1))
PY

# Lite-STEP's Datum choice: the exported build in /opt/datum, driven as a source would be
mkdir -p "$HOME/.ginnung"
printf '{"kind": "source", "path": "/opt/datum", "godot": "/opt/datum/bin/godot"}\n' > "$HOME/.ginnung/datum.json"

cd /work
export PYTHONPATH=/work
# A provider error ("The model failed to generate a response") ends pi's turn without a retry
# (willRetry false), which ended a run with most of its clock left. pi then resumes its own session
# (--continue), at most AH_RESUMES times; the harness's wall clock still stops the run.
prompt="${AH_PROMPT:-Read the brief in /work/${AH_BRIEF} and carry it out. Work only in /work.}"
resumes=0
cont=()
while :; do
  say "pi start $(date -u +%FT%TZ)${cont:+ (resume $resumes after a provider error)}"
  pi -p --mode json --provider gate --model "$AH_MODEL" --api-key dummy-token-held-by-the-gate \
     --tools read,bash,edit,write,grep,find,ls --no-extensions --no-skills --no-prompt-templates --no-themes \
     --no-approve --session-dir /work/.pi-session "${cont[@]}" "$prompt" < /dev/null | tee /tmp/pi-out.jsonl
  rc=${PIPESTATUS[0]}
  say "pi exit $rc $(date -u +%FT%TZ)"
  last=$(grep -o '"stopReason":"[a-zA-Z]*"' /tmp/pi-out.jsonl | tail -1)
  [[ "$last" == '"stopReason":"error"' && $resumes -lt ${AH_RESUMES:-3} ]] || break
  resumes=$((resumes + 1))
  cont=(--continue)
  prompt="The model provider failed on the last request; nothing of yours was lost. Continue where you left off."
done
exit $rc
