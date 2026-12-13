#!/usr/bin/env python3
"""Typed-input guard: what is placed by looking at a photo goes in a record, never in a script.

Spec "Pixel evidence by source and fixed measuring tools", decision D2: no pixel coordinate, per-photo label or
per-photo branch in a script. They go in the photo's trace record (``trace.json``, contract survey-trace), where
they stay visible, checkable and reusable. This guard reads every Python file under ``tools/`` (its syntax tree,
never by running it) and refuses:

* **a pixel literal next to a photo id**: a dict, list or tuple literal that holds a photo's id (``"photo-03"``,
  a render's ``"C1-s3-02"``) beside two or more number literals, or a dict whose key is a photo id and whose
  value holds two or more number literals;
* **a branch on a photo**: a comparison of a photo's id with a string literal (``pid == "photo-04"``), or of a
  photo's number with a number literal (``if i in (2, 6, 9)`` where ``i`` counts photos);
* **a per-photo table**: a literal list or dict, defined in the file, indexed by a photo's number
  (``LABELS[i]``).

A photo's number is a name that ``enumerate`` binds over something named for photos (``for i, ph in
enumerate(ev["photos"])``), that indexes something named for photos (``E["photos"][i - 1]``), or a name that says
so itself (``photo_no``, ``photo_index``). A line that must stay as it is carries ``# typed-input: ok <why>``.

    python .github/typed_input_guard/typed_input_guard.py [paths ...]     # default: every tools/**/*.py

Exit 0 clean, 1 on a finding. Stdlib only.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PHOTO_ID = re.compile(r"^(photo[-_]?\d{1,3}|[A-Z]\d+-s\d+-\d{2,3})$", re.IGNORECASE)
PHOTO_WORD = re.compile(r"photo", re.IGNORECASE)
NUMBER_NAME = re.compile(r"^(photo|ph|pid)_?(no|num|number|index|idx|i|n)$", re.IGNORECASE)
PRAGMA = "typed-input: ok"


def _is_photo_id(node) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and bool(PHOTO_ID.match(node.value))


def _numbers(node) -> int:
    """Number literals in a subtree (a negative number counts once)."""
    return sum(1 for n in ast.walk(node)
               if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool))


def _mentions_photo(node) -> bool:
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and PHOTO_WORD.search(n.id):
            return True
        if isinstance(n, ast.Attribute) and PHOTO_WORD.search(n.attr):
            return True
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and PHOTO_WORD.search(n.value):
            return True
    return False


def _names(node) -> set:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _int_literals(node) -> bool:
    """A number literal, or a literal tuple / list / set of them."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, int) and not isinstance(node.value, bool)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return _int_literals(node.operand)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return bool(node.elts) and all(_int_literals(e) for e in node.elts)
    return False


def _literal_table(node) -> bool:
    """A list, tuple or dict literal of constants only (at any depth)."""
    if not isinstance(node, (ast.List, ast.Tuple, ast.Dict)):
        return False
    return all(isinstance(n, (ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.UnaryOp, ast.USub, ast.Load))
               for n in ast.walk(node))


class _Scope(ast.NodeVisitor):
    """One function (or the module's top level): its photo-number names, then its findings."""

    def __init__(self, tables: set):
        self.tables = tables
        self.numbers: set = set()
        self.found: list = []

    # -- which names count photos --------------------------------------------------------------------------------
    def collect(self, body) -> None:
        for stmt in body:
            for n in ast.walk(stmt):
                if isinstance(n, (ast.For, ast.comprehension)) and isinstance(n.iter, ast.Call) \
                        and isinstance(n.iter.func, ast.Name) and n.iter.func.id == "enumerate" \
                        and n.iter.args and _mentions_photo(n.iter.args[0]) \
                        and isinstance(n.target, ast.Tuple) and isinstance(n.target.elts[0], ast.Name):
                    self.numbers.add(n.target.elts[0].id)
                if isinstance(n, ast.Subscript) and _mentions_photo(n.value) and not _is_photo_id(n.slice):
                    s = n.slice
                    if not (isinstance(s, ast.Constant) and isinstance(s.value, str)):
                        self.numbers |= _names(s)
                if isinstance(n, ast.Name) and NUMBER_NAME.match(n.id):
                    self.numbers.add(n.id)

    def _photo_number(self, node) -> bool:
        if isinstance(node, ast.Name):
            return node.id in self.numbers
        if isinstance(node, ast.BinOp):     # i - 1, i + 1
            return self._photo_number(node.left) or self._photo_number(node.right)
        return False

    # -- findings --------------------------------------------------------------------------------------------------
    def visit_Dict(self, node):
        for k, v in zip(node.keys, node.values):
            if k is not None and _is_photo_id(k) and _numbers(v) >= 2:
                self.found.append((node.lineno, "pixel literal next to a photo id", k.value))
        self.generic_visit(node)

    def _sequence(self, node):
        ids = [e for e in node.elts if _is_photo_id(e)]
        if ids and sum(_numbers(e) for e in node.elts if not _is_photo_id(e)) >= 2:
            self.found.append((node.lineno, "pixel literal next to a photo id", ids[0].value))
        self.generic_visit(node)

    visit_List = _sequence
    visit_Tuple = _sequence

    def visit_Compare(self, node):
        sides = [node.left, *node.comparators]
        for s in sides:
            if _is_photo_id(s) or (isinstance(s, (ast.Tuple, ast.List, ast.Set)) and any(_is_photo_id(e) for e in s.elts)):
                self.found.append((node.lineno, "branch on a photo", ast.unparse(node)))
                break
        else:
            if any(self._photo_number(s) for s in sides) and any(_int_literals(s) for s in sides):
                self.found.append((node.lineno, "branch on a photo's number", ast.unparse(node)))
        self.generic_visit(node)

    def visit_Subscript(self, node):
        table = (isinstance(node.value, ast.Name) and node.value.id in self.tables) or _literal_table(node.value)
        if table and self._photo_number(node.slice):
            self.found.append((node.lineno, "per-photo table", ast.unparse(node)))
        self.generic_visit(node)

    def visit_FunctionDef(self, node):     # a nested function is its own scope
        return

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_Lambda = visit_FunctionDef


def _params(fn) -> list:
    a = fn.args
    return [x.arg for x in (*a.posonlyargs, *a.args)]


def _calls(body, functions: dict):
    """Calls in a scope (not in its nested functions) to the file's own functions."""
    stack = list(body)
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in functions:
            yield n
        stack.extend(ast.iter_child_nodes(n))


def check_source(text: str, name: str = "<string>") -> list:
    """Findings in one file's source: ``[(line, kind, what)]``."""
    tree = ast.parse(text, filename=name)
    tables = {t.id for stmt in tree.body if isinstance(stmt, ast.Assign) and _literal_table(stmt.value)
              for t in stmt.targets if isinstance(t, ast.Name)}
    functions = {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    scopes = {None: _Scope(tables)}
    scopes[None].collect(tree.body)
    for fname, fn in functions.items():
        scopes[fname] = _Scope(tables)
        scopes[fname].collect(fn.body)
    bodies = {None: tree.body, **{k: f.body for k, f in functions.items()}}
    # a photo's number passed to one of the file's functions is one there, and back: a parameter that counts
    # photos makes the caller's argument one
    for _ in range(6):
        changed = False
        for caller, body in bodies.items():
            sc = scopes[caller]
            for call in _calls(body, functions):
                callee = call.func.id
                params = _params(functions[callee])
                pairs = list(zip(params, call.args)) + [(k.arg, k.value) for k in call.keywords if k.arg in params]
                for param, arg in pairs:
                    if sc._photo_number(arg) and param not in scopes[callee].numbers:
                        scopes[callee].numbers.add(param)
                        changed = True
                    if param in scopes[callee].numbers and isinstance(arg, ast.Name) and arg.id not in sc.numbers:
                        sc.numbers.add(arg.id)
                        changed = True
        if not changed:
            break
    lines = text.splitlines()
    found = []
    for key, body in bodies.items():
        sc = scopes[key]
        for stmt in body:
            sc.visit(stmt)
        found.extend(sc.found)
    return sorted({f for f in found if PRAGMA not in (lines[f[0] - 1] if f[0] - 1 < len(lines) else "")})


def files(args: list) -> list:
    if args:
        return [Path(a) for a in args]
    return sorted(p for p in (ROOT / "tools").rglob("*.py") if ".cache" not in p.parts and "node_modules" not in p.parts)


def main(argv: list) -> int:
    bad = 0
    paths = files(argv)
    for p in paths:
        try:
            found = check_source(p.read_text(encoding="utf-8"), str(p))
        except SyntaxError as e:
            print(f"{p}: cannot parse ({e})")
            bad += 1
            continue
        for line, kind, what in found:
            print(f"{p}:{line}: {kind}: {what}")
            bad += 1
    if bad:
        print(f"\nTyped-input guard: {bad} finding(s). What is placed by looking at a photo (a pixel, a label, which "
              "photo needs what) goes in the photo's trace record (tools/survey/trace.py), never in a script. A line "
              f"that must stay carries '# {PRAGMA} <why>'.")
        return 1
    print(f"Typed-input guard: {len(paths)} files, clean.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
