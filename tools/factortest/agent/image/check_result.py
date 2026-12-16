"""Does a result file hold to factortest-result, the way the scorer reads it? No truth here: only the contract.

    python /opt/harness/check_result.py handoff/L1/result.json

Prints every problem, each with its place in the file, and exits 1; prints "ok" and exits 0 when the scorer would
take the file. The run's clock line names this check; it is the scorer's own ``validate`` (copied into the image
as ``factortest_contract.py``) plus the value shapes it then asks of each part.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), "/work"]

#: numbers each part's value holds, by suffix (None: a multiple of 3, at least 2 points)
SIZES = {"corners": 24, "size": 3, "centre": 3, "radius": 1, "centreline": None}
WHAT = {"corners": "one box's 8 corners, 8 x 3 (a single point is not a box)", "size": "3 numbers",
        "centre": "3 numbers", "radius": "1 number (a sphere's; a tube's is one per centreline point)", "centreline": "N x 3 points, N at least 2"}


def _count(v) -> int:
    return sum(_count(x) for x in v) if isinstance(v, list) else 1


def problems(doc) -> list[str]:
    import factortest_contract as C
    errs = list(C.validate(doc))
    shape = doc.get("shape") if isinstance(doc, dict) else None
    for name, p in (shape.items() if isinstance(shape, dict) else []):
        suffix = name.rsplit(".", 1)[-1]
        if suffix not in SIZES or not isinstance(p, dict) or "value" not in p:
            continue
        n, want = _count(p["value"]), SIZES[suffix]
        line = shape.get(name.rsplit(".", 1)[0] + ".centreline") if suffix == "radius" else None
        if isinstance(line, dict) and "value" in line:
            # a tube: one radius per centreline point, as the scorer reads it (score.score_tube)
            pts = _count(line["value"]) // 3
            if n != pts:
                errs.append(f"shape.{name}.value: a tube's radius is one number per centreline point ({pts}), "
                            f"not {n}")
            continue
        if (want is None and (n % 3 or n < 6)) or (want is not None and n != want):
            errs.append(f"shape.{name}.value: {WHAT[suffix]}, not {n} number(s)")
    return errs


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__.strip().split("\n\n")[1].strip())
        return 2
    path = Path(argv[0]).resolve()
    if path.suffix != ".json" or not path.is_relative_to(Path.cwd().resolve()):
        print(f"{argv[0]}: a .json file under the working folder")
        return 2
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"{argv[0]}: {e}")
        return 1
    errs = problems(doc)
    for e in errs:
        print(e)
    print("ok" if not errs else f"{len(errs)} problem(s): the scorer refuses this file")
    return 1 if errs else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
