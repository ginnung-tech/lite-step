"""``lite-step blender push <model.py | model.ifc>``: put a model into the Blender you have open.

The Lite-STEP extension's server must be running in Blender (the Lite-STEP panel). A ``.py`` is
compiled first. When the compile wrote a surfaces file beside the IFC, the push names it, and Blender
textures the model from it. Run by ``lite_step.__main__`` from this checkout; it imports nothing of
the extension (which needs ``bpy``).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Optional

DEFAULT_PORT = 9876


def _compile(script: Path) -> Path:
    """Run the script as its author does (`python model.py`), so what it declares holds (a `base_ifc`
    to patch, for one). A Lite-STEP script writes `output.ifc` beside itself; one that does not is
    reported as not compiled."""
    out = script.with_name("output.ifc")
    before = out.stat().st_mtime_ns if out.is_file() else None
    # The script's absolute path, never its bare name: a file name is not read as an option.
    ran = subprocess.run([sys.executable, str(script.resolve())], cwd=script.parent)
    if ran.returncode != 0 or not out.is_file() or out.stat().st_mtime_ns == before:
        raise SystemExit(f"error: {script.name} did not compile to {out.name}")
    return out


def push(ifc: Path, port: int = DEFAULT_PORT, blend: Optional[str] = None, timeout: float = 30.0) -> dict:
    """Send ``ifc`` to Blender on this computer and wait for its answer. Returns Blender's reply."""
    try:
        from websockets.sync.client import connect
    except ImportError as exc:
        raise SystemExit("error: `lite-step blender push` needs the `websockets` package (pip install websockets)") from exc

    data = ifc.read_bytes()
    header = {"type": "ifc.push", "version": "1.4", "id": f"cli-{ifc.stem}", "direction": "to-blender",
              "filename": ifc.name, "sizeBytes": len(data)}
    sidecar = ifc.with_name(ifc.stem + ".surfaces.json")
    if sidecar.is_file():
        header["surfacesPath"] = str(sidecar.resolve())
    if blend:
        # Blender has its own working directory: the path is made absolute here.
        header["blendPath"] = str(Path(blend).expanduser().resolve())
    try:
        # No Origin header: a program on this computer, which the server accepts as such.
        with connect(f"ws://127.0.0.1:{port}", open_timeout=5, max_size=None) as ws:
            ws.send(json.dumps(header))
            ws.send(data)
            while True:
                reply = json.loads(ws.recv(timeout=timeout))
                if reply.get("type") in ("status", "error") and reply.get("id") == header["id"]:
                    reply["surfaces"] = "surfacesPath" in header
                    return reply
    except (OSError, TimeoutError) as exc:
        raise SystemExit(f"error: no Lite-STEP server in Blender on port {port} ({exc}). Start it in Blender's "
                         "Lite-STEP panel.") from exc


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="lite-step blender")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push", help="compile (a .py) and load the model into the Blender you have open")
    p.add_argument("model", help="a Lite-STEP script (.py) or a compiled .ifc")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--blend", help="a .blend presentation shell to open the model in")
    args = parser.parse_args(argv)

    model = Path(args.model).resolve()
    if not model.is_file():
        print(f"error: no such file: {model}", file=sys.stderr)
        return 2
    if model.suffix.lower() not in (".py", ".ifc"):
        print("error: give a .py script or a .ifc", file=sys.stderr)
        return 2
    ifc = _compile(model) if model.suffix.lower() == ".py" else model
    reply = push(ifc, args.port, args.blend)
    if reply.get("type") == "error":
        print(f"error: Blender refused the model: {reply.get('error')}", file=sys.stderr)
        return 1
    # Blender acknowledges the model before it applies anything, so this says what was sent.
    print(f"sent {ifc.name} to Blender" + (", naming its surfaces file (Blender's console says what it applied)" if reply["surfaces"]
                                            else " (no surfaces file beside it: flat colours)"))
    return 0
