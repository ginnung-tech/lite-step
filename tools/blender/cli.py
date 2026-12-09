"""``lite-step blender push <model.py | model.ifc>``: put a model into the Blender you have open.

The Lite-STEP extension's server must be running in Blender (the Lite-STEP panel). A ``.py`` is
compiled first. When the compile wrote a surfaces file beside the IFC, the push names it, and Blender
textures the model from it. Run by ``lite_step.__main__`` from this checkout; it imports nothing of
the extension (which needs ``bpy``).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Optional

DEFAULT_PORT = 9876
CLIENT = "lite-step-cli"


def _by_path(name: str, path: Path):
    """A module beside this one, loaded by path: this tool is run from the checkout, not imported as a package."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _proof():
    return _by_path("lite_step_tools_blender_local_proof", Path(__file__).with_name("local_proof.py"))


def _ticket(api: str, device: str, nonce: str) -> Optional[str]:
    """A ticket from this computer's sign-in (``lite-step auth``), None when not signed in to ``api``."""
    store = _by_path("lite_step_tools_auth_store", Path(__file__).resolve().parents[1] / "auth" / "store.py")
    t = store.Auth().ticket(api, device, nonce, warn=lambda m: print(m, file=sys.stderr))
    return t["ticket"] if t else None


def _closed(exc) -> tuple:
    """(code, reason) of a closed connection, across websockets versions."""
    rcvd = getattr(exc, "rcvd", None)
    if rcvd is not None:
        return rcvd.code, rcvd.reason
    return getattr(exc, "code", None), getattr(exc, "reason", "")


def _prove(ws, proof, skip_ticket: bool, ticket=None) -> Optional[str]:
    """local-bridge 2.0: read Blender's hello and answer with a ticket or the secret. Returns the hello's ``auth``
    reading for errors; raises ConnectionClosed when Blender refuses."""
    hello = json.loads(ws.recv(timeout=10))
    if not isinstance(hello.get("auth"), dict):
        return None              # a 1.x add-on: no proof asked for
    chosen = proof.choose_proof(hello, "blender", ticket or _ticket, skip_ticket=skip_ticket,
                                warn=lambda m: print(m, file=sys.stderr))
    ws.send(json.dumps({"type": "status", "status": "connected", "client": CLIENT, **chosen}))
    reply = json.loads(ws.recv(timeout=10))
    if reply.get("type") != "status" or reply.get("status") != "verified":
        raise SystemExit(f"error: Blender answered the proof with {reply.get('type')!r}, not verified")
    return reply["verified"].get("by")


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


def push(ifc: Path, port: int = DEFAULT_PORT, blend: Optional[str] = None, timeout: float = 30.0,
         ticket=None) -> dict:
    """Send ``ifc`` to Blender on this computer and wait for its answer. Returns Blender's reply.

    Blender asks who this is first (local-bridge 2.0): a ticket from this computer's Ginnung sign-in, else the
    secret Blender wrote for this OS user. A ticket Blender could not check is retried once with the secret."""
    try:
        from websockets.sync.client import connect
        from websockets.exceptions import ConnectionClosed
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
    proof = _proof()
    try:
        for skip_ticket in (False, True):
            try:
                # No Origin header: a program on this computer, which proves who it is.
                with connect(f"ws://127.0.0.1:{port}", open_timeout=5, max_size=None) as ws:
                    _prove(ws, proof, skip_ticket, ticket)
                    ws.send(json.dumps(header))
                    ws.send(data)
                    while True:
                        reply = json.loads(ws.recv(timeout=timeout))
                        if reply.get("type") in ("status", "error") and reply.get("id") == header["id"]:
                            reply["surfaces"] = "surfacesPath" in header
                            return reply
            except ConnectionClosed as exc:
                code, reason = _closed(exc)
                if code == proof.REFUSED and reason == "ticket:unverified" and not skip_ticket:
                    print("Blender could not check the Ginnung ticket; trying the local secret", file=sys.stderr)
                    continue
                if code == proof.REFUSED:
                    raise SystemExit(f"error: Blender refused this program ({reason}). Sign in on this computer with "
                                     "`lite-step auth login`, or run it as the same OS user as Blender.") from None
                raise SystemExit(f"error: Blender closed the connection ({code} {reason})") from None
        raise SystemExit("error: Blender refused this program")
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
