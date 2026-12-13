"""Does Datum draw in this container, on which renderer, and how fast? Runs inside the agent-run image.

    python3 datum_check.py --out <folder> [--job <job.json>] [--gl d3d12|llvmpipe]

Starts the exported Datum (``/opt/datum/bin/godot``) over its standard input and output, as Lite-STEP's drivers
do, and asks it for one ``stage.render``: the job given (a factortest render job), or a small one of its own (the
ground, the sun and one camera). Writes ``<out>/datum-check.json``: the GL renderer the engine got (``glxinfo``
on the same display and driver), the seconds to the engine's hello and to the render, and the pictures.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DATUM = Path("/opt/datum")


def gl_renderer(gl: str) -> str:
    env = dict(os.environ)
    if gl == "d3d12":
        env.update(GALLIUM_DRIVER="d3d12", LD_LIBRARY_PATH="/usr/lib/wsl/lib")
    else:
        env.update(GALLIUM_DRIVER="llvmpipe", LIBGL_ALWAYS_SOFTWARE="1")
    p = subprocess.run(["glxinfo", "-B"], capture_output=True, text=True, env=env, timeout=60)
    for ln in p.stdout.splitlines():
        if "OpenGL renderer string" in ln:
            return ln.split(":", 1)[1].strip()
    return f"unknown (glxinfo exit {p.returncode}: {p.stderr.strip()[-300:]})"


def small_job(out: Path) -> dict:
    """The ground under the sun, seen by one camera 1.7 m up looking slightly down: enough to show a GPU draws."""
    return {"out": str(out), "image": {"width": 640, "height": 480, "fovY": 50.0, "far": 2000.0},
            "sun": {"pitch": -35.0, "yaw": 30.0, "energy": 1.0},
            "ground": {"size": 400.0, "texturePx": 512, "tiles": 80, "coarseTiles": 4, "frequency": 0.02,
                       "skyBelow": [0.7, 0.7, 0.7], "seed": 0},
            "quads": [], "spheres": [], "meshes": [],
            "cameras": [{"id": "check-00", "origin": [0.0, 1.7, 8.0],
                         "basis": [[1.0, 0.0, 0.0], [0.0, 0.966, -0.259], [0.0, 0.259, 0.966]]}],
            "checkPoints": [[0.0, 0.0, 0.0]]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--job", type=Path)
    ap.add_argument("--gl", choices=("d3d12", "llvmpipe"), default=os.environ.get("DATUM_GL", "d3d12"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ["DATUM_GL"] = a.gl
    sys.path.insert(0, str(DATUM))
    from tools import ginnung_native as gn  # Datum's client, compiled in the image

    if a.job:
        job = a.job
    else:
        job = a.out / "job" / "job.json"
        job.parent.mkdir(parents=True, exist_ok=True)
        job.write_text(json.dumps(small_job(job.parent)), encoding="utf-8")
    rec = {"gl": a.gl, "renderer": gl_renderer(a.gl), "job": str(job)}
    t0 = time.monotonic()
    log = a.out / "engine.log"
    with open(a.out / "engine-stderr.log", "wb") as err:
        proc = subprocess.Popen([str(DATUM / "bin" / "godot"), "--log-file", str(log), "--", "--control", "stdio",
                                 "--out", str(a.out / "engine-out")],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err)
    try:
        c = gn.Client(gn.client._StdioTransport(proc), "script", gn.client.CLIENT_NAME, 120)
        rec["helloS"] = round(time.monotonic() - t0, 2)
        t1 = time.monotonic()
        reply = c.call("stage.render", timeout=1800, job=str(job))
        rec["renderS"] = round(time.monotonic() - t1, 2)
        rec["ok"] = True
        rec["reply"] = {k: v for k, v in (reply or {}).items() if k != "cameras"}
        rec["pictures"] = sorted(str(p) for p in job.parent.glob("*.png") if p.stem.startswith(("C", "check")))
        c.close()
    except Exception as e:  # noqa: BLE001 - the check reports every failure, with the engine's log
        rec["ok"] = False
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["engineLog"] = log.read_text(errors="replace")[-3000:] if log.is_file() else ""
    finally:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()
    rec["totalS"] = round(time.monotonic() - t0, 2)
    (a.out / "datum-check.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({k: rec.get(k) for k in ("ok", "gl", "renderer", "helloS", "renderS", "error")}))
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
