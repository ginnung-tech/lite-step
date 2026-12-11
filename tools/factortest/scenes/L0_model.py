"""Test scene L0's original model, as a Lite-STEP project: the marker board (2 x 1 m, 2 mm thick, its print on
top at z = 2 mm) centred on the origin. The factor test harness compiles it once per scene for the review deck;
the markers' own corners are the scene's ground truth (scenes/L0.json, tools/factortest/scene.py)."""
import pathlib as _pathlib
import sys as _sys

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[3]))

from lite_step import compile_main  # noqa: E402
from lite_step.models import Box, Point, Project, Slab, Storey  # noqa: E402


def generate_project():
    proj = Project(name="L0 marker board")
    ground = Storey(name="ground", elevation=0)
    proj.add_storey(ground)
    board = Slab(name="board")
    board.add(Box(name="print", start=Point(x=-1000, y=-500, z=0), end=Point(x=1000, y=500, z=2),
                  material="Paper", color="#FFFFFF"))
    ground.add(board)
    return proj


if __name__ == "__main__":
    compile_main(generate_project())
