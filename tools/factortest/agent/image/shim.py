"""Datum's Python tools as bytecode only, for the agent-run image (Dockerfile, stage ``datum-tools``).

    python3 shim.py <tools source> <out>

Every module is compiled to a sourceless ``.pyc`` beside where its ``.py`` was (Python imports those when no
``.py`` is there); tests are left out. Lite-STEP recognises a Datum source by three files it reads as text
(``tools/datum/locate.py``: ``SOURCE_MARKERS`` and the ``PROTOCOL`` line of the client), so those three get a
``.py`` shim of a few lines that swaps itself for the compiled module (``_<name>_impl.pyc``) on import. The shims
hold no Datum code: the protocol version and an import.
"""
from __future__ import annotations

import py_compile
import re
import shutil
import sys
from pathlib import Path

#: the files Lite-STEP reads as text, relative to tools/
MARKERS = ("ginnung_native/launch.py", "ginnung_native/client.py", "ifc_bundle/bundle.py")
_PROTOCOL = re.compile(r'^PROTOCOL\s*=\s*"(\d+\.\d+)"', re.MULTILINE)

SHIM = '''"""Datum's {name} module, shipped compiled (the agent-run image holds no Datum source): this swaps itself for it."""
{protocol}import importlib as _importlib
import sys as _sys

_sys.modules[__name__] = _importlib.import_module(__name__.rsplit(".", 1)[0] + "._{name}_impl")
'''


def build(src: Path, out: Path) -> list[str]:
    src, out = src.resolve(), out.resolve()
    if not src.is_dir():
        raise SystemExit(f"{src} is not a folder")
    if out.exists():
        raise SystemExit(f"{out} exists")
    made = []
    for py in sorted(src.rglob("*.py")):
        rel = py.relative_to(src)
        if "tests" in rel.parts or "__pycache__" in rel.parts:
            continue
        key = rel.as_posix()
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if key in MARKERS:
            name = py.stem
            m = _PROTOCOL.search(py.read_text(encoding="utf-8"))
            protocol = f'PROTOCOL = "{m.group(1)}"\n' if m else ""
            py_compile.compile(str(py), cfile=str(target.with_name(f"_{name}_impl.pyc")), doraise=True,
                               dfile=f"<datum>/{rel.with_name(f'_{name}_impl.py').as_posix()}")
            target.write_text(SHIM.format(name=name, protocol=protocol), encoding="utf-8")
        else:
            py_compile.compile(str(py), cfile=str(target.with_suffix(".pyc")), doraise=True,
                               dfile=f"<datum>/{key}")
        made.append(key)
    for extra in src.rglob("*"):  # data files the tools read (schemas, templates), never code
        rel = extra.relative_to(src)
        if extra.is_file() and extra.suffix not in (".py", ".pyc") and "tests" not in rel.parts \
                and "__pycache__" not in rel.parts and extra.suffix in (".json", ".txt"):
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(extra, out / rel)
    missing = [m for m in MARKERS if not (out / m).is_file()]
    if missing:
        raise SystemExit(f"no {missing} in {src}: not a Datum source's tools")
    return made


if __name__ == "__main__":
    n = build(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"compiled {len(n)} modules; shims for {', '.join(MARKERS)}")
