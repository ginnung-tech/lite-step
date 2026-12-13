"""Draw a project's slides with a Datum engine of our own. Run by ``lite-step datum slides``, never imported.

    python slides_drive.py --datum <source> --godot <godot> --project <folder> --out <folder> --size WxH
                           --python <builder python> [--captions] --views <view> [<view> ...]

Like ``drive.py`` it runs in its own process (the Datum source owns ``tools`` here) and talks to the engine it
starts over its standard input and output: no control port, so nothing is shared with the Datum a person or
another agent has open, a closed window elsewhere cannot stop it, and a sandbox that refuses loopback sockets
does not matter. The engine opens the project, shows each slide's view by name and captures it, then quits.
With ``--captions`` (a JSON list on standard input, one ``{title, about?}`` or null per view) each capture draws its slide's words
over the picture (native-control 0.50 ``capture {caption}``); an engine older than 0.50 is refused before anything
is drawn.

The last line on stdout is a JSON object: ``{"ok": true, "files": [...], "project": {...}}`` or
``{"ok": false, "error": "...", "engineLog": "..."}``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import stdio_engine  # this folder's; imports nothing from Lite-STEP

CAPTION_PROTOCOL = (0, 50)  # native-control 0.50: `capture {caption}`


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datum", required=True)
    ap.add_argument("--godot", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="1600x1000")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--captions", action="store_true", help="read the captions from stdin")
    ap.add_argument("--views", nargs="+", required=True)
    a = ap.parse_args(argv)
    captions = [None] * len(a.views)
    if a.captions:
        captions = json.loads(sys.stdin.read())
        if not isinstance(captions, list) or len(captions) != len(a.views):
            raise SystemExit(f"--captions must be a JSON list of {len(a.views)} (one per view)")

    src = Path(a.datum).resolve()
    sys.path.insert(0, str(src))
    os.environ["GODOT_BIN"] = a.godot
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    w, h = (int(v) for v in a.size.lower().split("x"))

    def body(work: Path, engines: list) -> dict:
        gn, launch = stdio_engine.client(src)
        c = stdio_engine.start(gn, launch, out_dir=work / "captures", log_dir=work,
                               extra=[*launch.builder_flags(a.python)])
        engines.append(c)
        if any(captions):
            protocol = c.hello.get("protocol")
            if gn.parse_protocol(protocol) < CAPTION_PROTOCOL:
                raise RuntimeError(f"this Datum speaks native-control {protocol}; a slide's caption needs 0.50 or "
                                   f"newer: update the Datum at {src} (git fetch, then git merge --ff-only origin/main)")
        opened = c.call("project.open", repo=str(Path(a.project).resolve()), timeout=1800)
        files = []
        for i, view in enumerate(a.views):
            c.call("view.set", name=view)
            extra = {"caption": captions[i]} if captions[i] else {}
            shot = c.call("capture", w=w, h=h, passes=["rgb"], timeout=300, **extra)
            target = out / f"{i + 1:02d}-{view}.png"
            shutil.copy2(shot["files"]["rgb"], target)
            files.append(str(target))
            print(f"[slides] {target.name}", file=sys.stderr, flush=True)
        return {"files": files, "project": {k: opened.get(k) for k in ("projectId", "name", "commit") if k in opened}}

    return stdio_engine.driven("lite-step-slides-", body)


if __name__ == "__main__":
    sys.exit(main())
