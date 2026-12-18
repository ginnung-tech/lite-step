#!/usr/bin/env bash
# Builds the agent-run image (README "Agent runs"), on Linux or WSL with Docker. Not run by CI: it needs the private
# Datum source, locally, and nothing of it leaves this machine (the image is local; never push it).
#
#   tools/factortest/agent/image/build.sh --datum <Datum source clone> --commit <Datum commit> \
#       --godot <Godot 4.7.2 Linux editor> --templates <Godot_v4.7.2-stable_export_templates.tpz> [--tag ah-run:<x>]
#
# 1. Copies the Datum source at --commit into a work folder (a local clone: no network) and exports its
#    "Datum Linux" preset with the official Godot 4.7.2 editor and its own export templates (self-contained, ._sc_:
#    nothing is written to this machine's Godot user folder).
# 2. Puts the exported binary, the engine's project.godot and Datum's Python tools in the build context, with
#    this repository's requirements, and builds the image. The Dockerfile compiles the tools to bytecode in a
#    build stage; the final image holds no Datum source file.
# The work folder is $AH_WORK (default ~/agent-harness); an export already made there for the same commit is reused.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
W="${AH_WORK:-$HOME/agent-harness}"
TAG="ah-run:latest"
DATUM= COMMIT= GODOT= TPZ=
while [[ $# -gt 0 ]]; do
  case "$1" in
    --datum) DATUM="$2"; shift 2 ;;
    --commit) COMMIT="$2"; shift 2 ;;
    --godot) GODOT="$2"; shift 2 ;;
    --templates) TPZ="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
[[ -n "$DATUM" && -n "$COMMIT" && -n "$GODOT" && -n "$TPZ" ]] || { sed -n 2,14p "$0"; exit 2; }
[[ "$COMMIT" =~ ^[0-9a-f]{7,40}$ ]] || { echo "--commit is a commit hash" >&2; exit 2; }
mkdir -p "$W"

SRC="$W/datum-src"
[[ -d "$SRC/.git" ]] || git clone -q --no-checkout "$DATUM" "$SRC"
git -C "$SRC" fetch -q "$DATUM" "$COMMIT" 2>/dev/null || true
git -C "$SRC" -c advice.detachedHead=false checkout -q --force "$COMMIT"
FULL="$(git -C "$SRC" rev-parse HEAD)"

G="$W/godot-4.7.2-sc"
BIN="$G/Godot_v4.7.2-stable_linux.x86_64"
if [[ ! -x "$BIN" ]]; then
  mkdir -p "$G"; cp "$GODOT" "$BIN"; chmod +x "$BIN"; touch "$G/._sc_"
fi
T="$G/editor_data/export_templates/4.7.2.stable"
if [[ ! -f "$T/linux_release.x86_64" ]]; then
  mkdir -p "$T"
  python3 - "$TPZ" "$T" <<'PY'
import shutil, sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
for n in z.namelist():
    b = n.rsplit("/", 1)[-1]
    if b in ("linux_release.x86_64", "linux_debug.x86_64", "version.txt"):
        with z.open(n) as s, open(f"{sys.argv[2]}/{b}", "wb") as d:
            shutil.copyfileobj(s, d)
PY
  chmod +x "$T"/linux_*.x86_64
fi

OUT="$W/export-$FULL"
if [[ ! -x "$OUT/ginnung-datum.x86_64" ]]; then
  mkdir -p "$OUT"
  "$BIN" --headless --path "$SRC/engine" --import > "$OUT/import.log" 2>&1 || { tail -40 "$OUT/import.log"; exit 1; }
  "$BIN" --headless --path "$SRC/engine" --export-release "Datum Linux" "$OUT/ginnung-datum.x86_64" > "$OUT/export.log" 2>&1 \
    || { tail -40 "$OUT/export.log"; exit 1; }
fi

CTX="$W/image-ctx"
rm -rf "$CTX"
mkdir -p "$CTX/datum/engine"
cp "$OUT/ginnung-datum.x86_64" "$CTX/datum/"
cp "$SRC/release/LICENSE.txt" "$CTX/datum/LICENSE.txt"
cp "$SRC/engine/project.godot" "$CTX/datum/engine/"
cp -r "$SRC/tools" "$CTX/datum/tools"
cp "$REPO/requirements.txt" "$CTX/requirements.txt"
grep -v '^-r ' "$REPO/tools/factorgraph/requirements.txt" > "$CTX/factorgraph-requirements.txt"
cp "$HERE/Dockerfile" "$HERE/override.cfg" "$HERE/shim.py" "$HERE/godot-wrapper.sh" "$HERE/entry.sh" "$HERE/datum_check.py" "$HERE/check_result.py" "$CTX/"
cp "$HERE/../gate.py" "$HERE/../netpolicy.json" "$CTX/"
# harness.digest: what a suite checks before it runs on this image (harness_digest.py, run.check_image). The commit
# is read with safe.directory set: WSL's git refuses a Windows checkout under /mnt/c, which read as "unknown".
docker build -t "$TAG" --label "datum.commit=$FULL" \
  --label "lite-step.commit=$(git -c safe.directory='*' -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)" \
  --label "harness.digest=$(python3 "$HERE/../harness_digest.py")" "$CTX"
rm -rf "$CTX"
echo "built $TAG (Datum $FULL)"
