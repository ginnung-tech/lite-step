"""Does a result file hold to factortest-result, the way the scorer reads it? No truth here: only the contract.

    python /opt/harness/check_result.py handoff/L1/result.json

Prints every problem, each with its place in the file, and exits 1; prints "ok" and exits 0 when the scorer would
take the file. The run's clock line names this check. It is the blind copy's own ``tools/results`` check (the same
module the scorer reads results through), run from the copy at /work.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path[:0] = ["/work", str(Path.cwd())]


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__.strip().split("\n\n")[1].strip())
        return 2
    path = Path(argv[0]).resolve()
    if path.suffix != ".json" or not path.is_relative_to(Path.cwd().resolve()):
        print(f"{argv[0]}: a .json file under the working folder")
        return 2
    from tools.results.contract import main as check_main
    return check_main(["check", str(path)])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
