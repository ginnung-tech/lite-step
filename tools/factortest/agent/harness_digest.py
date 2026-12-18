"""The digest of the harness files the agent-run image is built from (README "Agent runs").

    python3 tools/factortest/agent/harness_digest.py      # prints it

``build.sh`` stamps it on the image as the label ``harness.digest``; a suite or a model check refuses an image whose
label differs from this checkout's (``run.check_image``). An image built before a change to the gate, the entry
script or the result check ran that change's runs on the old code: on 2026-12-18 a no-tape L1 was told by the
image's two-day-old result check that "no scale" was not allowed, and wrote a made-up scale as a figure.

Standard library only: build.sh runs it with the build machine's python3. Line ends count as LF, so a Windows
checkout and the WSL build read the same digest.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

AGENT = Path(__file__).resolve().parent
#: every file of this repository's that build.sh puts in the image, in a fixed order
FILES = ("image/Dockerfile", "image/entry.sh", "image/check_result.py", "image/datum_check.py", "image/shim.py",
         "image/godot-wrapper.sh", "image/override.cfg", "gate.py", "netpolicy.json")


def digest(agent: Path = AGENT) -> str:
    h = hashlib.sha256()
    for rel in FILES:
        h.update(rel.encode() + b"\0" + (agent / rel).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:16]


if __name__ == "__main__":
    print(digest(Path(sys.argv[1]) if len(sys.argv) > 1 else AGENT))
