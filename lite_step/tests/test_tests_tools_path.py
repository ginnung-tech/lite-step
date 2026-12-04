"""Importing a helper from ``lite_step/tests/tools`` leaves the repository's ``tools/`` importable (#124).

``lite_step/tests/tools`` is a regular package named ``tools``; the repository's ``tools/`` is a namespace package.
Python takes a regular package anywhere on ``sys.path`` over a namespace portion, so a helper that put
``lite_step/tests`` on ``sys.path`` made every later ``import tools.project`` fail in a full run.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_the_fuzz_helper_puts_the_repository_root_on_the_path_and_nothing_else():
    code = (
        "import sys, lite_step.tests.tools.fuzz_ifcopenshell as f\n"
        "from pathlib import Path\n"
        "print(Path(f.REPO).resolve())\n"
        "print(any(Path(p).resolve() == Path(f.__file__).resolve().parents[1] for p in sys.path if p))\n"
        "import tools.project\n"
        "print(Path(list(tools.project.__path__)[0]).resolve().parent)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                         env=dict(os.environ, PYTHONPATH=str(REPO)))
    assert out.returncode == 0, out.stderr[-2000:]
    repo_line, tests_on_path, tools_root = out.stdout.splitlines()[-3:]
    assert Path(repo_line) == REPO
    assert tests_on_path == "False", "lite_step/tests is on sys.path: its `tools` hides the repository's"
    assert Path(tools_root) == REPO / "tools"


def test_the_blend_scene_helper_puts_the_repository_root_on_the_path_and_finds_its_assets():
    # the same bug in a second helper: imported by test_material_assets_bundle, it put lite_step/tests on sys.path,
    # and the survey's process pool (spawned workers import tools.survey afresh) broke in a full run
    code = (
        "import sys, lite_step.tests.tools.build_blend_scene as b\n"
        "from pathlib import Path\n"
        "print(Path(b.ROOT).resolve())\n"
        "print(any(Path(p).resolve() == Path(b.__file__).resolve().parents[1] for p in sys.path if p))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                         env=dict(os.environ, PYTHONPATH=str(REPO)))
    assert out.returncode == 0, out.stderr[-2000:]
    root_line, tests_on_path = out.stdout.splitlines()[-2:]
    assert Path(root_line) == REPO and (REPO / "lite_step" / "assets").is_dir()
    assert tests_on_path == "False", "lite_step/tests is on sys.path: its `tools` hides the repository's"
