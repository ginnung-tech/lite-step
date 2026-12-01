"""``python -m tools.sim``: the same as ``lite-step sim``."""
import sys

from tools.sim.cli import main

if __name__ == "__main__":
    sys.exit(main())
