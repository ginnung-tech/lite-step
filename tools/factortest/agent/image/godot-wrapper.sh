#!/usr/bin/env bash
# The Godot that Lite-STEP's Datum drivers start (GODOT_BIN), in an agent-run container: the exported Linux Datum.
# Lite-STEP drives a Datum source as `$GODOT_BIN --path <source>/engine [renderer flags] ... -- --control stdio ...`;
# the exported build carries its project inside, so `--path` and `--headless` (before `--`) are dropped and an
# `--import` has nothing to do. It draws on the container's virtual display ($DISPLAY, started by entry.sh) with
# the Compatibility renderer (OpenGL): on the GPU through Mesa's d3d12 driver when DATUM_GL=d3d12 (WSL's /dev/dxg),
# else llvmpipe. GALLIUM_DRIVER is set here, for the engine only: Xvfb itself hangs when it sees d3d12.
set -euo pipefail
args=()
skip=0
after=0
for a in "$@"; do
  if (( after )); then args+=("$a"); continue; fi
  if (( skip )); then skip=0; continue; fi
  case "$a" in
    --) after=1; args+=("$a") ;;
    --path) skip=1 ;;
    --headless) ;;
    --import) exit 0 ;;
    *) args+=("$a") ;;
  esac
done
case "${DATUM_GL:-d3d12}" in
  d3d12)
    export GALLIUM_DRIVER=d3d12
    export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
  llvmpipe)
    export GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 ;;
  *) echo "DATUM_GL is d3d12 or llvmpipe, not ${DATUM_GL}" >&2; exit 2 ;;
esac
unset WAYLAND_DISPLAY
exec /opt/datum/ginnung-datum.x86_64 --display-driver x11 --rendering-method gl_compatibility \
  --rendering-driver opengl3 --audio-driver Dummy "${args[@]}"
