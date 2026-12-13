"""Render views of an IFC with a Datum source. Run by ``lite-step render``, never imported by it.

    python drive.py --datum <source> --godot <godot> --ifc <file.ifc> --out <folder> [--size N] [--sides ...] [--port N]

It runs in its own process because the Datum source has a ``tools`` package of its own, which would
clash with Lite-STEP's: here the source comes first on ``sys.path``. It

1. bundles the IFC the way Datum opens models (``python -m tools.ifc_bundle``, in the source),
2. starts Datum's engine in render mode with a window, over its standard input and output (no port:
   ``stdio_engine.py``); with ``--port`` it connects to the Datum running there instead (``lite-step render
   --shared``: the window a person sees, which then shows the rendered model),
3. loads the bundle, frames every drawn element from each side and captures the ``rgb`` and ``id``
   passes, and writes the picture and, beside it, what is in it: ``<prefix><side>.elements.json``,
4. stops only the engine it started (a Datum it connected to keeps running).

The elements file is the capture's own list (native-control ``capture``): the elements in view, closest
first, at most 100, each with its visibility (visible, partly or hidden, what hides it, its box on the
picture) and ``visibleShare``, its share of the picture's pixels. The ``id`` pass is what gives the share
and the box; without it both are null.

The last line on stdout is a JSON object:
``{"ok": true, "views": [{"side", "file", "elementsFile", "elements", "elementsTotal"}], "elements", "triangles"}``
or ``{"ok": false, "error": "..."}``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import stdio_engine  # this folder's; imports nothing from Lite-STEP (the Datum source owns `tools` here)

# Drawing aids Datum does not draw (native-control: IfcAnnotation, IfcSpace, IfcOpeningElement and its
# subtype, IfcVirtualElement); framing on them would frame what is not in the picture.
NOT_DRAWN = {"IfcAnnotation", "IfcSpace", "IfcOpeningElement", "IfcOpeningStandardCase", "IfcVirtualElement"}


def say(msg: str) -> None:
    print(f"[render] {msg}", file=sys.stderr, flush=True)


def in_view(side: str, picture: str, size: int, shot: dict) -> dict:
    """The capture's list of what is in the picture, kept as Datum gave it (closest first)."""
    return {
        "picture": picture,
        "side": side,
        "imageW": size,
        "imageH": size,
        "camera": shot["camera"],
        "elements": shot["elements"],
        "elementsTotal": shot["elementsTotal"],
        "elementsTruncated": shot["elementsTruncated"],
        "distanceFrom": shot["distanceFrom"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datum", required=True)
    ap.add_argument("--godot", required=True)
    ap.add_argument("--ifc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--sides", nargs="+", required=True)
    ap.add_argument("--prefix", default="render_")
    ap.add_argument("--port", type=int, help="draw in the Datum running on this control port instead of an engine of our own")
    a = ap.parse_args(argv)

    src = Path(a.datum).resolve()
    sys.path.insert(0, str(src))
    os.environ["GODOT_BIN"] = a.godot
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ifc = Path(a.ifc).resolve()

    def body(work: Path, engines: list) -> dict:
        glb = work / (ifc.stem + ".glb")
        t0 = time.monotonic()
        bundled = subprocess.run([sys.executable, "-m", "tools.ifc_bundle", str(ifc), "-o", str(glb)],
                                 cwd=src, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if bundled.returncode != 0:
            raise RuntimeError(f"Datum could not bundle {ifc.name}:\n{bundled.stdout[-4000:]}")
        say(f"bundled {ifc.name} in {time.monotonic() - t0:.1f} s")
        meta = json.loads(glb.with_suffix(".meta.json").read_text(encoding="utf-8"))
        refs = [e["globalId"] or e["name"] for e in meta["elements"]
                if e.get("ifcClass") not in NOT_DRAWN and (e.get("globalId") or e.get("name"))]
        if not refs:
            raise RuntimeError(f"{ifc.name} has no element Datum draws")

        gn, launch = stdio_engine.client(src)
        if a.port is not None:
            # The shared Datum: connected to, never started or stopped here (its window stays the person's).
            c = gn.connect(a.port, source="script")
            shared.append(c)
            say(f"drawing in the Datum on port {a.port}")
        else:
            # Over the engine's standard input and output, not a port: sandboxes may refuse loopback sockets.
            c = stdio_engine.start(gn, launch, out_dir=work / "captures", log_dir=work)
            engines.append(c)
        loaded = c.call("model.load", path=str(glb), timeout=600)
        say(f"Datum shows {loaded['elements']} elements, {loaded['triangles']} triangles")
        views = []
        for side in a.sides:
            c.call("camera.frame", refs=refs, side=side, margin=0.08)
            shot = c.call("capture", w=a.size, h=a.size, passes=["rgb", "id"], timeout=300)
            target = out / f"{a.prefix}{side}.png"
            shutil.copy2(shot["files"]["rgb"], target)
            listed = out / f"{a.prefix}{side}.elements.json"
            listed.write_text(json.dumps(in_view(side, target.name, a.size, shot), indent=1), encoding="utf-8")
            views.append({"side": side, "file": str(target), "elementsFile": str(listed),
                          "elements": len(shot["elements"]), "elementsTotal": shot["elementsTotal"]})
            say(f"{side}: {target.name}, {len(shot['elements'])} of {shot['elementsTotal']} elements listed")
        return {"views": views, "elements": loaded["elements"], "triangles": loaded["triangles"]}

    shared: list = []
    try:
        return stdio_engine.driven("lite-step-render-", body)
    finally:
        for c in shared:
            c.close()


if __name__ == "__main__":
    sys.exit(main())
