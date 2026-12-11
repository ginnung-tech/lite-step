"""The factor graph's command line. Run it by path, from the repository root:

    python tools/factorgraph/cli.py model <evidence.json> [--out solution.json]

Models the scene from an evidence file (tools/factorgraph/model.py names its shape) and writes the solved graph:
estimates, covariance per node, residual per factor, the evidence hash and the solve version.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.factorgraph import model as M  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="factorgraph")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("model", help="model a scene from an evidence file")
    p.add_argument("evidence", type=Path)
    p.add_argument("--out", type=Path, help="default: solution.json beside the evidence")
    a = ap.parse_args(argv)
    sol, report = M.model_scene(a.evidence)
    out = a.out or a.evidence.parent / "solution.json"
    out.write_text(json.dumps({**sol.to_json(), "frontEnd": report}, indent=1), encoding="utf-8")
    bad = sum(1 for r in sol.residuals if r.get("enabled") and not r["inlier"])
    print(f"wrote {out}: {len(sol.estimates)} nodes, {len(sol.residuals)} factors ({bad} outside 99%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
