"""The records of the ``sim-solver`` contract, read strictly: ``solver.json``, a scenario, a result.

An unknown key, a missing one or a wrong value is refused with its dotted path
(:class:`SimError`). Nothing is repaired and nothing is guessed.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from tools.survey.layers import LayerError, npy_bytes as _npy_bytes, read_npy as _read_npy

VERSION = "1.0"
LEVELS = ("experimental", "preview", "full")
EXPORTS = ("spaces", "openings", "walkable", "voxels", "frame", "thermal", "materials", "terminals", "surfaces")
ENVS = ("builtin", "uv", "cargo", "dotnet", "none")
KINDS = ("field", "vectors", "displacement", "diagram", "fracture", "samples", "cloud", "paths", "states", "series", "events")
MEANS = ("walk", "queue", "wait", "stairs_down", "stairs_up", "ramp", "door", "window", "ladder", "chute",
         "lift", "wheelchair", "assisted", "refuge", "out")
QUANTITIES = ("air_temperature", "surface_temperature", "air_velocity", "pressure", "co2", "smoke_density",
              "visibility", "occupant_density", "utilisation", "displacement", "count", "wait_time", "speed",
              "air_flow", "area", "heat_flow", "force", "moment", "irradiance", "temperature")
UNITS = ("m", "s", "m/s", "degC", "K", "W", "W/m2", "l/s", "Pa", "persons", "1")
ELEMENT_TYPES = ("|u1", "<u2", "<i2", "<u4", "<f2", "<f4")
SCHEMA_KEYS = ("type", "properties", "required", "items", "minItems", "maxItems", "enum", "const", "minimum",
               "maximum", "default", "title", "description", "additionalProperties", "x-unit", "x-ref", "x-ui", "x-file")
SCHEMA_TYPES = ("object", "array", "number", "integer", "string", "boolean")
_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
_SOLVER_ID = re.compile(r"[a-z0-9-]+\.[a-z0-9-]+")
_SEMVER = re.compile(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)")
_ITEM_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,30}")
_RUN_ID = re.compile(r"run-[0-9a-f]{12}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_HEX40 = re.compile(r"[0-9a-f]{40}")
_PROGRAM = re.compile(r"[a-z0-9][a-z0-9._-]*")
_ONE_BOUND = r"\s*(>=|<=|==|>|<)\s*(\d+(?:\.\d+)*)\s*"
_VERSION_SPEC = re.compile(rf"{_ONE_BOUND}(?:,{_ONE_BOUND})*")
_PROGRAM_IN_ARGV = re.compile(r"\{program:([^}]*)\}")
_FILE_PART = re.compile(r"[A-Za-z0-9._-]+")
_EXTENSION = re.compile(r"[a-z0-9]{1,12}")
_CALENDAR = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")
#: A file a scenario names lies under this folder beside the scenario.
INPUT_FILES = "inputs"
MAX_FILE_PATH = 200
RESULT_FILE = "result.json"
MUST_BE_OBJECT = "must be an object"
MUST_BE_LIST = "must be a list"
MUST_BE_FULL_LIST = "must be a non-empty list"
MUST_BE_ABOVE_0 = "must be above 0"
UNKNOWN_KEY = "unknown key"
USED_TWICE = "used twice"


class SimError(ValueError):
    """A record that breaks the contract, or a run that cannot be made. ``path`` is where."""

    def __init__(self, path: str, reason: str):
        self.path, self.reason = path, reason
        super().__init__(f"{path}: {reason}" if path else reason)


def npy_bytes(array: np.ndarray, descr: str) -> bytes:
    return _npy_bytes(array, descr)


def read_npy(path: Path) -> np.ndarray:
    try:
        return _read_npy(path)
    except (LayerError, OSError) as exc:
        raise SimError(Path(path).name, str(exc)) from exc


def gz(data: bytes) -> bytes:
    return gzip.compress(data, compresslevel=6, mtime=0)


def write_json(path: Path, doc: Any) -> None:
    """Written beside, then renamed: a reader never sees half a record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def model_storeys(run: Path) -> list[dict]:
    """The model's storeys for a result's ``storeys``: ``[{ref, globalId, elevationM}]``, lowest first,
    as the run's ``spaces`` input states them. A model with no storey gives an empty list; nothing is
    made up from rooms or geometry. A run that was not given ``spaces`` is refused, not read as "none"."""
    source = Path(run) / "in" / "model" / "spaces.json"
    if not source.is_file():
        raise SimError("needs", "the solver writes the model's storeys and so needs the export 'spaces' (in/model/spaces.json is missing)")
    stated = json.loads(source.read_text(encoding="utf-8")).get("storeys", [])
    return sorted(({"ref": s["ref"], "globalId": s["globalId"], "elevationM": float(s["elevationM"])} for s in stated),
                  key=lambda s: s["elevationM"])


def canonical_sha256(doc: Any) -> str:
    """The contract's hash of a scenario: keys sorted, no insignificant whitespace, UTF-8."""
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------ small checks

def _keys(obj: Any, required: Sequence[str], optional: Sequence[str], path: str) -> dict:
    if not isinstance(obj, dict):
        raise SimError(path, MUST_BE_OBJECT)
    for key in obj:
        if key not in required and key not in optional:
            raise SimError(f"{path}.{key}" if path else key, UNKNOWN_KEY)
    for key in required:
        if key not in obj:
            raise SimError(f"{path}.{key}" if path else key, "missing")
    return obj


def _text(v: Any, path: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise SimError(path, "must be a non-empty string")
    return v


def _num(v: Any, path: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise SimError(path, "must be a number")
    return float(v)


def _whole(v: Any, path: str, least: int = 0) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < least:
        raise SimError(path, f"must be a whole number, at least {least}")
    return v


def _one_of(v: Any, allowed: Sequence[str], path: str) -> str:
    if v not in allowed:
        raise SimError(path, f"must be one of {', '.join(allowed)}")
    return v


def _match(v: Any, pattern: re.Pattern, path: str, what: str) -> str:
    if not isinstance(v, str) or not pattern.fullmatch(v):
        raise SimError(path, f"must be {what}")
    return v


# ------------------------------------------------------------------------ solver.json

def input_file(value: Any, extensions: Sequence[str], path: str) -> str:
    """A file a scenario names (``x-file``): a path under ``inputs/`` beside the scenario. Returns
    the part after ``inputs/``, which is where it lies in ``<run>/in/files/``."""
    if not isinstance(value, str) or not value or len(value) > MAX_FILE_PATH:
        raise SimError(path, f"must name a file under {INPUT_FILES}/ (at most {MAX_FILE_PATH} characters)")
    parts = value.split("/")
    if parts[0] != INPUT_FILES or len(parts) < 2:
        raise SimError(path, f"must start with {INPUT_FILES}/: a file the scenario names lies beside it, under {INPUT_FILES}/")
    if any(not _FILE_PART.fullmatch(part) or set(part) == {"."} for part in parts):
        raise SimError(path, "each part of the path is of A-Z, a-z, 0-9, '.', '_' and '-', and none is '.' or '..'")
    if "." not in parts[-1] or parts[-1].rsplit(".", 1)[1].lower() not in extensions:
        raise SimError(path, f"must end in .{' or .'.join(extensions)}")
    return "/".join(parts[1:])


def file_inputs(schema: dict, value: Any, path: str = "inputs") -> list[tuple[str, str, str]]:
    """Every file ``value`` names where ``schema`` says ``x-file``: ``(path, the value, where it lies in in/files/)``."""
    if schema.get("type") == "object" and isinstance(value, dict):
        return [found for key, sub in schema.get("properties", {}).items() if key in value
                for found in file_inputs(sub, value[key], f"{path}.{key}")]
    if "x-file" in schema:
        return [(path, value, input_file(value, schema["x-file"]["extensions"], path))]
    return []


def check_schema(schema: Any, path: str = "inputs", in_list: bool = False) -> None:
    """The restricted JSON Schema a solver may use for its inputs."""
    if not isinstance(schema, dict):
        raise SimError(path, MUST_BE_OBJECT)
    for key in schema:
        if key not in SCHEMA_KEYS:
            raise SimError(f"{path}.{key}", UNKNOWN_KEY)
    kind = _one_of(schema.get("type"), SCHEMA_TYPES, f"{path}.type")
    if kind == "object":
        if schema.get("additionalProperties") is not False:
            raise SimError(f"{path}.additionalProperties", "must be false on every object")
        props = schema.get("properties", {})
        if not isinstance(props, dict):
            raise SimError(f"{path}.properties", MUST_BE_OBJECT)
        for name, sub in props.items():
            check_schema(sub, f"{path}.properties.{name}", in_list)
        for i, name in enumerate(schema.get("required", [])):
            if name not in props:
                raise SimError(f"{path}.required[{i}]", f"'{name}' is not a property")
    elif "additionalProperties" in schema or "properties" in schema or "required" in schema:
        raise SimError(path, "properties, required and additionalProperties belong to an object")
    if kind == "array":
        if "items" not in schema:
            raise SimError(f"{path}.items", "missing")
        check_schema(schema["items"], f"{path}.items", True)
    if "x-unit" in schema:
        _one_of(schema["x-unit"], UNITS, f"{path}.x-unit")
    if "x-ui" in schema:
        _one_of(schema["x-ui"], ("slider", "choice", "curve"), f"{path}.x-ui")
        if schema["x-ui"] == "curve":
            # a curve is points [x, y] (1.16): an array of arrays of exactly two numbers
            pair = schema.get("items") if kind == "array" else None
            if not (isinstance(pair, dict) and pair.get("type") == "array" and pair.get("minItems") == 2
                    and pair.get("maxItems") == 2 and isinstance(pair.get("items"), dict)
                    and pair["items"].get("type") in ("number", "integer")):
                raise SimError(f"{path}.x-ui", "a curve is an array of [x, y] pairs: items an array of exactly 2 numbers")
    if "x-file" in schema:
        if kind != "string" or in_list or "default" in schema:
            raise SimError(f"{path}.x-file", "belongs to a string that is not in a list and has no default")
        named = _keys(schema["x-file"], ("extensions",), (), f"{path}.x-file")["extensions"]
        if not isinstance(named, list) or not named or not all(isinstance(e, str) and _EXTENSION.fullmatch(e) for e in named):
            raise SimError(f"{path}.x-file.extensions", "must list extensions in lower case, without the dot")
    if "x-ref" in schema:
        ref = _keys(schema["x-ref"], ("ifcClass",), (), f"{path}.x-ref")
        if not isinstance(ref["ifcClass"], list) or not ref["ifcClass"] or not all(isinstance(c, str) and c.startswith("Ifc") for c in ref["ifcClass"]):
            raise SimError(f"{path}.x-ref.ifcClass", "must be a list of IFC class names")


def check_solver(doc: Any) -> dict:
    d = _keys(doc, ("simSolver", "id", "version", "title", "author", "licence", "source", "method", "level", "needs",
                    "inputs", "outputs", "budget", "run"), ("requires", "ask"), "")
    if d["simSolver"] != VERSION:
        raise SimError("simSolver", f"must be \"{VERSION}\"")
    _match(d["id"], _SOLVER_ID, "id", "<vendor>.<name>, each part of a-z, 0-9 and -")
    _match(d["version"], _SEMVER, "version", "a semantic version (1.2.3)")
    for key in ("title", "author", "licence"):
        _text(d[key], key)
    _one_of(d["source"], ("builtin", "project", "user"), "source")
    method = _keys(d["method"], ("summary", "validFor"), ("validation",), "method")
    _text(method["summary"], "method.summary")
    _text(method["validFor"], "method.validFor")
    for i, v in enumerate(method.get("validation", [])):
        item = _keys(v, ("case", "report"), (), f"method.validation[{i}]")
        _text(item["case"], f"method.validation[{i}].case")
        _text(item["report"], f"method.validation[{i}].report")
    _one_of(d["level"], LEVELS, "level")
    if not isinstance(d["needs"], list):
        raise SimError("needs", MUST_BE_LIST)
    for i, need in enumerate(d["needs"]):
        if not isinstance(need, dict) or "export" not in need:
            raise SimError(f"needs[{i}].export", "missing")
        kind = _one_of(need["export"], EXPORTS, f"needs[{i}].export")
        extra = {"voxels": ("cellM", "owners"), "walkable": ("cellM", "floors"), "materials": ("psets",), "terminals": ("ifcClass",)}.get(kind, ())
        _keys(need, ("export",), extra, f"needs[{i}]")
        if "psets" in need and (not isinstance(need["psets"], list) or not need["psets"]
                                or not all(isinstance(n, str) and n for n in need["psets"])):
            raise SimError(f"needs[{i}].psets", "must be a list of property set names")
        if "floors" in need and need["floors"] != "all":
            raise SimError(f"needs[{i}].floors", "must be \"all\" when given")
        if "cellM" in need and not isinstance(need["cellM"], dict):
            if _num(need["cellM"], f"needs[{i}].cellM") <= 0:
                raise SimError(f"needs[{i}].cellM", MUST_BE_ABOVE_0)
        elif isinstance(need.get("cellM"), dict):
            src = _keys(need["cellM"], ("from",), ("divide",), f"needs[{i}].cellM")
            if not isinstance(src["from"], str) or not src["from"].startswith("inputs."):
                raise SimError(f"needs[{i}].cellM.from", "must be \"inputs.<key>\"")
            div = src.get("divide", 1)
            if isinstance(div, bool) or not isinstance(div, int) or not 1 <= div <= 8:
                raise SimError(f"needs[{i}].cellM.divide", "must be a whole number from 1 to 8")
    check_schema(d["inputs"])
    if d["inputs"].get("type") != "object":
        raise SimError("inputs.type", "must be \"object\"")
    if not isinstance(d["outputs"], list) or not d["outputs"]:
        raise SimError("outputs", MUST_BE_FULL_LIST)
    seen = set()
    for i, out in enumerate(d["outputs"]):
        o = _keys(out, ("id", "kind"), ("when",), f"outputs[{i}]")
        _match(o["id"], _ITEM_ID, f"outputs[{i}].id", "an item id")
        _one_of(o["kind"], KINDS, f"outputs[{i}].kind")
        if "when" in o:                          # 1.8: written only when the scenario gives this input
            props = d["inputs"].get("properties", {})
            if not isinstance(o["when"], str) or o["when"] not in props:
                raise SimError(f"outputs[{i}].when", "must name one of the solver's inputs")
            if o["when"] in d["inputs"].get("required", []) or "default" in props[o["when"]]:
                raise SimError(f"outputs[{i}].when", f"names '{o['when']}', which is always given (it is required or has a default)")
        if o["id"] in seen:
            raise SimError(f"outputs[{i}].id", USED_TWICE)
        seen.add(o["id"])
    run = _keys(d["run"], ("env", "gpu", "timeoutS"), ("argv",), "run")
    _one_of(run["env"], ENVS, "run.env")
    _one_of(run["gpu"], ("none", "optional", "required"), "run.gpu")
    if _num(run["timeoutS"], "run.timeoutS") <= 0:
        raise SimError("run.timeoutS", MUST_BE_ABOVE_0)
    if run["env"] == "builtin":
        if "argv" in run:
            raise SimError("run.argv", "a built-in solver has no argv")
        if d["source"] != "builtin":
            raise SimError("run.env", "only a built-in solver runs as builtin")
        if d["budget"] is None:
            raise SimError("budget", "a built-in solver states its budget")
        if "requires" in d:
            raise SimError("requires", "a built-in solver requires no outside program")
    else:
        argv = run.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(a, str) and a for a in argv):
            raise SimError("run.argv", "must be a non-empty list of strings")
        programs = check_requires(d.get("requires", []))
        for i, arg in enumerate(argv):
            for name in _PROGRAM_IN_ARGV.findall(arg):
                if name not in programs:
                    raise SimError(f"run.argv[{i}]", f"names the program '{name}', which requires does not list")
    if "ask" in d:
        check_ask(d["ask"], builtin=run["env"] == "builtin", programs=check_requires(d.get("requires", [])))
    if d["budget"] is not None:
        if not isinstance(d["budget"], dict) or not d["budget"]:
            raise SimError("budget", "must be an object or null")
        for key, v in d["budget"].items():
            if _num(v, f"budget.{key}") <= 0:
                raise SimError(f"budget.{key}", MUST_BE_ABOVE_0)
    return d


def check_requires(requires: Any) -> list[str]:
    """The outside programs a solver says it needs (1.7). Returns their names."""
    if not isinstance(requires, list):
        raise SimError("requires", "must be a list")
    names: list[str] = []
    for i, item in enumerate(requires):
        r = _keys(item, ("program",), ("version", "versionArgv", "get"), f"requires[{i}]")
        _match(r["program"], _PROGRAM, f"requires[{i}].program", "a program's name in a-z, 0-9, '.', '_' and '-'")
        if r["program"] in names:
            raise SimError(f"requires[{i}].program", USED_TWICE)
        names.append(r["program"])
        if "version" in r:
            _match(r["version"], _VERSION_SPEC, f"requires[{i}].version", "bounds like \">=23.1\" or \">=3.0, <4\"")
        if "versionArgv" in r:
            said = r["versionArgv"]
            if not isinstance(said, list) or len(said) > 8 or not all(isinstance(a, str) and a for a in said):
                raise SimError(f"requires[{i}].versionArgv", "must be a list of at most 8 non-empty strings")
        if "get" in r and not (isinstance(r["get"], str) and r["get"].startswith("https://") and len(r["get"]) <= 300
                               and not any(c.isspace() for c in r["get"])):
            raise SimError(f"requires[{i}].get", "must be an https:// address")
    return names


def version_fits(found: str, spec: str) -> bool:
    """Whether the dotted number ``found`` meets every bound of ``spec`` (already checked)."""
    def parts(text: str, width: int) -> tuple[int, ...]:
        numbers = [int(n) for n in text.split(".")]
        return tuple(numbers + [0] * (width - len(numbers)))

    for op, bound in re.findall(r"(>=|<=|==|>|<)\s*(\d+(?:\.\d+)*)", spec):
        width = max(found.count("."), bound.count(".")) + 1
        a, b = parts(found, width), parts(bound, width)
        if not {">=": a >= b, "<=": a <= b, "==": a == b, ">": a > b, "<": a < b}[op]:
            return False
    return True


# ------------------------------------------------------------------------ scenario

def check_value(schema: dict, value: Any, path: str) -> None:
    """``value`` against a schema :func:`check_schema` accepted."""
    kind = schema["type"]
    if "const" in schema and value != schema["const"]:
        raise SimError(path, f"must be {json.dumps(schema['const'])}")
    if "enum" in schema and value not in schema["enum"]:
        raise SimError(path, f"must be one of {', '.join(json.dumps(e) for e in schema['enum'])}")
    if kind == "object":
        if not isinstance(value, dict):
            raise SimError(path, MUST_BE_OBJECT)
        props = schema.get("properties", {})
        for key in value:
            if key not in props:
                raise SimError(f"{path}.{key}", UNKNOWN_KEY)
        for key in schema.get("required", []):
            if key not in value:
                raise SimError(f"{path}.{key}", "missing")
        for key, v in value.items():
            check_value(props[key], v, f"{path}.{key}")
    elif kind == "array":
        if not isinstance(value, list):
            raise SimError(path, MUST_BE_LIST)
        if len(value) < schema.get("minItems", 0):
            raise SimError(path, f"needs at least {schema['minItems']} item(s)")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise SimError(path, f"takes at most {schema['maxItems']} item(s)")
        for i, v in enumerate(value):
            check_value(schema["items"], v, f"{path}[{i}]")
        if schema.get("x-ui") == "curve":
            for i in range(1, len(value)):
                if not value[i][0] > value[i - 1][0]:
                    raise SimError(f"{path}[{i}][0]", "a curve's x rises from point to point")
    elif kind in ("number", "integer"):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise SimError(path, "must be a number")
        if kind == "integer" and not float(value).is_integer():
            raise SimError(path, "must be a whole number")
        if "minimum" in schema and value < schema["minimum"]:
            raise SimError(path, f"must be at least {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise SimError(path, f"must be at most {schema['maximum']}")
    elif kind == "string":
        if not isinstance(value, str):
            raise SimError(path, "must be a string")
        if "x-file" in schema:
            input_file(value, schema["x-file"]["extensions"], path)
    elif not isinstance(value, bool):
        raise SimError(path, "must be true or false")


def with_defaults(schema: dict, value: Any) -> Any:
    """``value`` with the schema's defaults filled in for absent keys (objects only, recursively)."""
    if schema.get("type") == "object" and isinstance(value, dict):
        out = {k: with_defaults(schema["properties"][k], v) for k, v in value.items()}
        for key, sub in schema.get("properties", {}).items():
            if key not in out and "default" in sub:
                out[key] = sub["default"]
        return out
    if schema.get("type") == "array" and isinstance(value, list):
        return [with_defaults(schema["items"], v) for v in value]
    return value


# ------------------------------------------------------------------------ asking a solver (1.17)

ASK_VERSION = "1.0"
#: What a question may name, in 1.17.
ASK_AT = ("element",)


def check_ask(ask: Any, *, builtin: bool, programs: Sequence[str] = ()) -> dict:
    """A solver.json's ``ask``: the values it answers, what a question may name, and how it is asked."""
    a = _keys(ask, ("values", "at"), ("argv",), "ask")
    if not isinstance(a["values"], list) or not 1 <= len(a["values"]) <= 8:
        raise SimError("ask.values", "must be a list of 1 to 8 values")
    seen: set[str] = set()
    for i, v in enumerate(a["values"]):
        one = _keys(v, ("id", "quantity", "unit"), (), f"ask.values[{i}]")
        _match(one["id"], _ITEM_ID, f"ask.values[{i}].id", "an item id")
        _one_of(one["quantity"], QUANTITIES, f"ask.values[{i}].quantity")
        _one_of(one["unit"], UNITS, f"ask.values[{i}].unit")
        if one["id"] in seen:
            raise SimError(f"ask.values[{i}].id", USED_TWICE)
        seen.add(one["id"])
    if not isinstance(a["at"], list) or not a["at"]:
        raise SimError("ask.at", MUST_BE_FULL_LIST)
    for i, kind in enumerate(a["at"]):
        _one_of(kind, ASK_AT, f"ask.at[{i}]")
    if len(set(a["at"])) != len(a["at"]):
        raise SimError("ask.at", "names a place twice")
    if builtin:
        if "argv" in a:
            raise SimError("ask.argv", "a built-in solver has no argv: the runner asks its library")
    else:
        argv = a.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(x, str) and x for x in argv):
            raise SimError("ask.argv", "must be a non-empty list of strings")
        for i, arg in enumerate(argv):
            for name in _PROGRAM_IN_ARGV.findall(arg):
                if name not in programs:
                    raise SimError(f"ask.argv[{i}]", f"names the program '{name}', which requires does not list")
    return a


def check_question(doc: Any, ask: Optional[dict] = None) -> dict:
    """A question to a solver (``ask/question.json``); against the solver's ``ask`` when given."""
    d = _keys(doc, ("ask", "value", "at"), ("t",), "")
    if d["ask"] != ASK_VERSION:
        raise SimError("ask", f"must be \"{ASK_VERSION}\"")
    _match(d["value"], _ITEM_ID, "value", "a value's id")
    at = _keys(d["at"], ("element",), ("room", "depthMm"), "at")
    _text(at["element"], "at.element")
    if "room" in at:
        _text(at["room"], "at.room")
    if "depthMm" in at and _num(at["depthMm"], "at.depthMm") < 0:
        raise SimError("at.depthMm", "must be 0 or more")
    if "t" in d and _num(d["t"], "t") < 0:
        raise SimError("t", "must be 0 or more")
    if ask is not None:
        ids = [v["id"] for v in ask["values"]]
        if d["value"] not in ids:
            raise SimError("value", f"this solver answers {', '.join(ids)}")
        if "element" not in ask["at"]:
            raise SimError("at", f"this solver is asked at {', '.join(ask['at'])}")
    return d


def check_answer(doc: Any) -> dict:
    """A solver's answer (``ask/answer.json``): a value with its method, or none with why."""
    d = _keys(doc, ("ask", "value", "unit", "quantity", "t", "where", "method"), ("why",), "")
    if d["ask"] != ASK_VERSION:
        raise SimError("ask", f"must be \"{ASK_VERSION}\"")
    _one_of(d["unit"], UNITS, "unit")
    _one_of(d["quantity"], QUANTITIES, "quantity")
    if _num(d["t"], "t") < 0:
        raise SimError("t", "must be 0 or more")
    _text(d["where"], "where")
    _text(d["method"], "method")
    if d["value"] is None:
        if "why" not in d:
            raise SimError("why", "an answer with no value says why")
        _text(d["why"], "why")
    else:
        _num(d["value"], "value")
        if "why" in d:
            raise SimError("why", "only an answer with no value says why")
    return d


def check_scenario(doc: Any, solver: Optional[dict] = None) -> dict:
    d = _keys(doc, ("scenario", "name", "title", "solver", "inputs"), (), "")
    if d["scenario"] != VERSION:
        raise SimError("scenario", f"must be \"{VERSION}\"")
    _match(d["name"], _NAME, "name", "a name of a-z, 0-9 and -, at most 63 long")
    _text(d["title"], "title")
    _match(d["solver"], _SOLVER_ID, "solver", "a solver id")
    if not isinstance(d["inputs"], dict):
        raise SimError("inputs", MUST_BE_OBJECT)
    if solver is not None:
        if solver["id"] != d["solver"]:
            raise SimError("solver", f"the scenario is for {d['solver']}, not {solver['id']}")
        check_value(solver["inputs"], d["inputs"], "inputs")
    return d


# ------------------------------------------------------------------------ result

def _file(root: Path, rel: Any, path: str) -> Path:
    if not isinstance(rel, str) or not rel or rel.startswith(("/", "\\")) or ".." in Path(rel).parts or ":" in rel:
        raise SimError(path, "must be a relative path inside the result")
    target = root / rel
    if not target.is_file():
        raise SimError(path, f"no such file: {rel}")
    return target


def _json_file(target: Path, path: str) -> Any:
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise SimError(path, f"{target.name} is not JSON ({exc})") from exc


def check_result(root: Path, *, solver: Optional[dict] = None, solver_sha256: Optional[str] = None,
                 level: Optional[str] = None, known_refs: Optional[set[str]] = None, inputs: Optional[dict] = None) -> dict:
    """Checks the result in ``root`` (the folder holding ``result.json``) as the contract says.

    With ``solver``, the result holds every output it declares; one with ``when`` (1.8) may be missing,
    and with the scenario's ``inputs`` as well it must be there exactly when that input is given.

    Returns ``{record, people, unresolvedRefs}``. Raises :class:`SimError` at the first offence.
    """
    root = Path(root)
    if not (root / RESULT_FILE).is_file():
        raise SimError(RESULT_FILE, "missing")
    d = _keys(_json_file(root / "result.json", "result.json"),
              ("result", "runId", "title", "sim", "frame", "units", "time", "compression", "grid", "items"), ("storeys", "cases"), "")
    if d["result"] != VERSION:
        raise SimError("result", f"must be \"{VERSION}\"")
    _match(d["runId"], _RUN_ID, "runId", "run- and 12 lower-case hex characters")
    _text(d["title"], "title")
    sim = _keys(d["sim"], ("solver", "version", "solverSha256", "level", "method", "scenario", "scenarioSha256",
                           "modelCommit", "inputsSha256", "device", "wallS"), (), "sim")
    _match(sim["solver"], _SOLVER_ID, "sim.solver", "a solver id")
    _match(sim["version"], _SEMVER, "sim.version", "a semantic version")
    for key in ("solverSha256", "scenarioSha256", "inputsSha256"):
        _match(sim[key], _HEX64, f"sim.{key}", "64 lower-case hex characters")
    _match(sim["modelCommit"], _HEX40, "sim.modelCommit", "40 lower-case hex characters")
    _one_of(sim["level"], LEVELS, "sim.level")
    _text(sim["method"], "sim.method")
    _match(sim["scenario"], _NAME, "sim.scenario", "a scenario name")
    _one_of(sim["device"], ("cpu", "gpu"), "sim.device")
    if _num(sim["wallS"], "sim.wallS") < 0:
        raise SimError("sim.wallS", "must not be negative")
    if solver is not None and (sim["solver"], sim["version"]) != (solver["id"], solver["version"]):
        raise SimError("sim.solver", f"the result says {sim['solver']} {sim['version']}; {solver['id']} {solver['version']} ran")
    if solver_sha256 is not None and sim["solverSha256"] != solver_sha256:
        raise SimError("sim.solverSha256", "is not the hash of the solver that ran")
    if level is not None and sim["level"] != level:
        raise SimError("sim.level", f"the run was granted '{level}', the result claims '{sim['level']}'")
    if d["frame"] != "z-up":
        raise SimError("frame", "must be \"z-up\"")
    if d["units"] != "m":
        raise SimError("units", "must be \"m\"")
    time = _keys(d["time"], ("t0", "dt", "frames", "complete"), ("calendar",), "time")
    if "calendar" in time:
        start = _keys(time["calendar"], ("start",), (), "time.calendar")["start"]
        _match(start, _CALENDAR, "time.calendar.start", "a date and hour as YYYY-MM-DDTHH:MM")
        try:
            datetime.strptime(start, "%Y-%m-%dT%H:%M")
        except ValueError:
            raise SimError("time.calendar.start", "is not a date and hour there is") from None
    _num(time["t0"], "time.t0")
    if _num(time["dt"], "time.dt") <= 0:
        raise SimError("time.dt", MUST_BE_ABOVE_0)
    frames = _whole(time["frames"], "time.frames", 1)
    if not isinstance(time["complete"], bool):
        raise SimError("time.complete", "must be true or false")
    suffix = {"gzip": ".npy.gz", "none": ".npy"}[_one_of(d["compression"], ("gzip", "none"), "compression")]
    grid_shape = _check_grid(d["grid"]) if d["grid"] is not None else None
    if not isinstance(d["items"], list) or not d["items"]:
        raise SimError("items", MUST_BE_FULL_LIST)

    ctx = _Reading(root=root, frames=frames, suffix=suffix, grid_shape=grid_shape)
    ctx.refs += _check_storeys(d.get("storeys", []))
    if "cases" in d:
        _check_cases(d["cases"], frames)
    seen: dict[str, str] = {}
    for i, item in enumerate(d["items"]):
        p = f"items[{i}]"
        if not isinstance(item, dict):
            raise SimError(p, MUST_BE_OBJECT)
        kind = _one_of(item.get("kind"), KINDS, f"{p}.kind")
        item_id = _match(item.get("id"), _ITEM_ID, f"{p}.id", "an item id")
        if item_id in seen:
            raise SimError(f"{p}.id", USED_TWICE)
        seen[item_id] = kind
        _ITEM_CHECKS[kind](ctx, item, p)
    if solver is not None:
        declared = {o["id"]: o["kind"] for o in solver["outputs"]}
        for out in solver["outputs"]:
            item_id, kind, when = out["id"], out["kind"], out.get("when")
            given = when is None or (inputs is not None and inputs.get(when) is not None)
            if when is not None and inputs is None:
                given = item_id in seen           # without the scenario either way is right
            if given and seen.get(item_id) != kind:
                more = f" when '{when}' is given" if when else ""
                raise SimError("items", f"the solver declares '{item_id}' ({kind}){more}; the result does not hold it")
            if not given and item_id in seen:
                raise SimError("items", f"'{item_id}' is written only when '{when}' is given; the scenario does not give it")
        for item_id in seen:
            if item_id not in declared:
                raise SimError("items", f"'{item_id}' is not an output the solver declares")
    unresolved = sorted({r for r in ctx.refs if known_refs is not None and r not in known_refs})
    return {"record": d, "people": ctx.people, "unresolvedRefs": unresolved}


@dataclass
class _Reading:
    """What checking the items of one result needs, and what it gathers."""
    root: Path
    frames: int
    suffix: str
    grid_shape: Optional[tuple[int, ...]]
    refs: list[str] = field(default_factory=list)
    people: int = 0
    bent: set[str] = field(default_factory=set)
    broken: dict[str, str] = field(default_factory=dict)     # globalId -> the fracture item's path


def _check_storeys(storeys: Any) -> list[str]:
    """Where the floors are: the model's storeys, lowest first; an empty list for a model with none.
    Returns their GlobalIds, which are refs like any other."""
    if not isinstance(storeys, list):
        raise SimError("storeys", MUST_BE_LIST)
    below = -math.inf
    for i, storey in enumerate(storeys):
        at = f"storeys[{i}]"
        st = _keys(storey, ("ref", "globalId", "elevationM"), (), at)
        _text(st["ref"], f"{at}.ref")
        _text(st["globalId"], f"{at}.globalId")
        level = _num(st["elevationM"], f"{at}.elevationM")
        if level < below:
            raise SimError(f"{at}.elevationM", "storeys are listed lowest first")
        below = level
    return [s["globalId"] for s in storeys]


def _check_cases(cases: Any, frames: int) -> None:
    """Which frames are which answer (contract 1.2): named, in frame order, never overlapping."""
    if not isinstance(cases, list) or not cases:
        raise SimError("cases", MUST_BE_FULL_LIST)
    seen: set[str] = set()
    after = 0
    for i, case in enumerate(cases):
        at = f"cases[{i}]"
        c = _keys(case, ("id", "title", "frames"), (), at)
        name = _match(c["id"], _ITEM_ID, f"{at}.id", "a case id")
        if name in seen:
            raise SimError(f"{at}.id", USED_TWICE)
        seen.add(name)
        _text(c["title"], f"{at}.title")
        if not isinstance(c["frames"], list) or len(c["frames"]) != 2:
            raise SimError(f"{at}.frames", "must be [first, last]")
        first, last = _whole(c["frames"][0], f"{at}.frames"), _whole(c["frames"][1], f"{at}.frames")
        if last < first or last >= frames:
            raise SimError(f"{at}.frames", f"must be [first, last] within the result's {frames} frame(s)")
        if first < after:
            raise SimError(f"{at}.frames", "cases are in frame order and do not overlap")
        after = last + 1


def _check_grid(grid: Any) -> tuple[int, ...]:
    g = _keys(grid, ("origin", "cellM", "shape"), (), "grid")
    if not isinstance(g["origin"], list) or len(g["origin"]) != 3:
        raise SimError("grid.origin", "must be [x, y, z]")
    for i, v in enumerate(g["origin"]):
        _num(v, f"grid.origin[{i}]")
    if _num(g["cellM"], "grid.cellM") <= 0:
        raise SimError("grid.cellM", MUST_BE_ABOVE_0)
    if not isinstance(g["shape"], list) or len(g["shape"]) != 3:
        raise SimError("grid.shape", "must be [nx, ny, nz]")
    return tuple(_whole(v, f"grid.shape[{i}]", 1) for i, v in enumerate(g["shape"]))


def _stored_values(data: np.ndarray, vectors: bool, scale: float, offset: float) -> np.ndarray:
    """The values an array stands for, without its "no data" entries: magnitudes for vectors."""
    if vectors:
        mags = np.linalg.norm(data.astype(np.float64), axis=-1)
        return mags[np.isfinite(mags)]
    values = data.astype(np.float64)
    if data.dtype.kind == "u":
        values = values[data != np.iinfo(data.dtype).max]
    return values[np.isfinite(values)] * scale + offset


def _check_space_field(ctx: _Reading, item: dict, p: str) -> None:
    """A number per room and frame (``on: "space"``): the whole run in one array, ``(frames, rooms)``."""
    _keys(item, ("id", "kind", "on", "quantity", "unit", "dtype", "scale", "offset", "range", "spaces"), (), p)
    _one_of(item["quantity"], QUANTITIES, f"{p}.quantity")
    _text(item["unit"], f"{p}.unit")
    _one_of(item["dtype"], ("<f4",), f"{p}.dtype")
    if (_num(item["scale"], f"{p}.scale"), _num(item["offset"], f"{p}.offset")) != (1, 0):
        raise SimError(f"{p}.scale", "a field on rooms is stored as it is: scale 1 and offset 0")
    if not isinstance(item["range"], list) or len(item["range"]) != 2:
        raise SimError(f"{p}.range", "must be [min, max]")
    lo, hi = _num(item["range"][0], f"{p}.range[0]"), _num(item["range"][1], f"{p}.range[1]")
    rooms = _json_file(_file(ctx.root, item["spaces"], f"{p}.spaces"), f"{p}.spaces")
    if not isinstance(rooms, list) or not rooms:
        raise SimError(f"{p}.spaces", MUST_BE_FULL_LIST)
    seen: set[str] = set()
    for i, room in enumerate(rooms):
        at = f"{p}.spaces[{i}]"
        r = _keys(room, ("ref", "globalId", "boxM"), (), at)
        if _text(r["ref"], f"{at}.ref") in seen:
            raise SimError(f"{at}.ref", USED_TWICE)
        seen.add(r["ref"])
        _text(r["globalId"], f"{at}.globalId")
        box = _keys(r["boxM"], ("min", "max"), (), f"{at}.boxM")
        corners = []
        for end in ("min", "max"):
            if not isinstance(box[end], list) or len(box[end]) != 3:
                raise SimError(f"{at}.boxM.{end}", "must be [x, y, z]")
            corners.append([_num(v, f"{at}.boxM.{end}[{k}]") for k, v in enumerate(box[end])])
        if any(hi_ < lo_ for lo_, hi_ in zip(*corners)):
            raise SimError(f"{at}.boxM", "max lies under min")
        ctx.refs.append(r["ref"])
    rel = f"{item['id']}/frames.npy"
    data = read_npy(_file(ctx.root, rel, f"{p} frames"))
    shape = (ctx.frames, len(rooms))
    if data.shape != shape or data.dtype != np.dtype("<f4"):
        raise SimError(rel, f"is {data.dtype.str} {data.shape}; the record says <f4 {shape}")
    values = data[np.isfinite(data)]
    tol = 1e-6 * max(1.0, abs(lo), abs(hi))
    if len(values) and (values.min() < lo - tol or values.max() > hi + tol):
        raise SimError(f"{p}.range", f"holds {values.min():g} to {values.max():g}, outside {lo:g} to {hi:g}")


def _check_field(ctx: _Reading, item: dict, p: str) -> None:
    vectors = item["kind"] == "vectors"
    if not vectors and item.get("on") == "space":
        _check_space_field(ctx, item, p)
        return
    on_element = not vectors and item.get("on") == "element"
    required = ["id", "kind", "on", "quantity", "unit", "dtype", "range"] + ([] if vectors else ["scale", "offset"])
    _keys(item, required + (["elements"] if on_element else []), () if on_element else (("tiers",) if vectors else ("tiers", "partition", "tolerance")), p)
    partitioned = "partition" in item or "tolerance" in item
    _one_of(item["on"], ("grid",) if vectors else ("grid", "element", "space"), f"{p}.on")
    _one_of(item["quantity"], QUANTITIES, f"{p}.quantity")
    _text(item["unit"], f"{p}.unit")
    dtype = _one_of(item["dtype"], ("<f2", "<f4") if vectors else ELEMENT_TYPES, f"{p}.dtype")
    if not isinstance(item["range"], list) or len(item["range"]) != 2:
        raise SimError(f"{p}.range", "must be [min, max]")
    lo, hi = _num(item["range"][0], f"{p}.range[0]"), _num(item["range"][1], f"{p}.range[1]")
    scale = 1.0 if vectors else _num(item["scale"], f"{p}.scale")
    offset = 0.0 if vectors else _num(item["offset"], f"{p}.offset")
    if on_element:
        names = _json_file(_file(ctx.root, item["elements"], f"{p}.elements"), f"{p}.elements")
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise SimError(f"{p}.elements", "must list GlobalIds")
        ctx.refs += names
        shape: tuple[int, ...] = (len(names),)
    elif ctx.grid_shape is None:
        raise SimError("grid", "is required by an item on the grid")
    else:
        shape = ctx.grid_shape + ((3,) if vectors else ())
    if partitioned:
        # 1.15: regions once (<u4, the grid's shape, 4294967295 = no data), each frame one <f4 value per region
        if "partition" not in item or "tolerance" not in item:
            raise SimError(f"{p}.{'tolerance' if 'partition' in item else 'partition'}", "a partitioned field gives both partition and tolerance")
        if _num(item["tolerance"], f"{p}.tolerance") <= 0:
            raise SimError(f"{p}.tolerance", MUST_BE_ABOVE_0)
        if dtype != "<f4" or not math.isclose(scale, 1.0, rel_tol=0.0, abs_tol=1e-12) or not math.isclose(offset, 0.0, abs_tol=1e-12):
            raise SimError(f"{p}.dtype", "a partitioned field is <f4 with scale 1 and offset 0")
        regions = read_npy(_file(ctx.root, item["partition"], f"{p}.partition"))
        if regions.shape != shape or regions.dtype != np.dtype("<u4"):
            raise SimError(item["partition"], f"is {regions.dtype.str} {regions.shape}; regions are <u4 {shape}")
        known = regions[regions != 4294967295]
        count = int(known.max()) + 1 if len(known) else 0
        if len(known) and len(np.unique(known)) != count:
            raise SimError(item["partition"], "the regions are not numbered 0 to R - 1, each used")
        shape = (count,)
    tol = 1e-6 * max(1.0, abs(lo), abs(hi)) + (1e-3 if dtype == "<f2" else 0.0)
    for frame in range(ctx.frames):
        rel = f"{item['id']}/{frame:05d}{ctx.suffix}"
        data = read_npy(_file(ctx.root, rel, f"{p} frame {frame}"))
        if data.shape != shape or data.dtype != np.dtype(dtype):
            raise SimError(rel, f"is {data.dtype.str} {data.shape}; the record says {dtype} {shape}")
        values = _stored_values(data, vectors, scale, offset)
        if len(values) and (values.min() < lo - tol or values.max() > hi + tol):
            raise SimError(f"{p}.range", f"frame {frame} holds {values.min():g} to {values.max():g}, outside {lo:g} to {hi:g}")


def _check_agents(ctx: _Reading, item: dict, p: str) -> int:
    agents = _json_file(_file(ctx.root, item["agents"], f"{p}.agents"), f"{p}.agents")
    if not isinstance(agents, list) or not agents:
        raise SimError(f"{p}.agents", MUST_BE_FULL_LIST)
    ids = set()
    for a, agent in enumerate(agents):
        ag = _keys(agent, ("id",), ("group", "widthM", "heightM"), f"{p}.agents[{a}]")
        _text(ag["id"], f"{p}.agents[{a}].id")
        if ag["id"] in ids:
            raise SimError(f"{p}.agents[{a}].id", USED_TWICE)
        ids.add(ag["id"])
    return len(agents)


def _check_paths(ctx: _Reading, item: dict, p: str) -> None:
    _keys(item, ("id", "kind", "agents", "means", "chunkFrames"), (), p)
    count = _check_agents(ctx, item, p)
    if not isinstance(item["means"], list) or not item["means"]:
        raise SimError(f"{p}.means", MUST_BE_FULL_LIST)
    for m, name in enumerate(item["means"]):
        _one_of(name, MEANS, f"{p}.means[{m}]")
    chunk = _whole(item["chunkFrames"], f"{p}.chunkFrames", 1)
    for c in range(math.ceil(ctx.frames / chunk)):
        want = min(chunk, ctx.frames - c * chunk)
        pos_rel, means_rel = f"{item['id']}/pos-{c:05d}{ctx.suffix}", f"{item['id']}/means-{c:05d}{ctx.suffix}"
        pos = read_npy(_file(ctx.root, pos_rel, f"{p} chunk {c}"))
        means = read_npy(_file(ctx.root, means_rel, f"{p} chunk {c}"))
        if pos.dtype != np.dtype("<f4") or pos.shape != (want, count, 3):
            raise SimError(pos_rel, f"is {pos.dtype.str} {pos.shape}; expected <f4 {(want, count, 3)}")
        if means.dtype != np.dtype("|u1") or means.shape != (want, count):
            raise SimError(means_rel, f"is {means.dtype.str} {means.shape}; expected |u1 {(want, count)}")
        if means.max(initial=0) > len(item["means"]):
            raise SimError(means_rel, f"holds the code {int(means.max())}; the list has {len(item['means'])} name(s)")
        absent = np.isnan(pos).any(axis=2)
        if np.isinf(pos).any() or (absent != (means == 0)).any():
            raise SimError(pos_rel, "a person is absent (NaN) exactly when its means code is 0")
    ctx.people = max(ctx.people, count)


def _check_states(ctx: _Reading, item: dict, p: str) -> None:
    _keys(item, ("id", "kind", "file"), (), p)
    name = item["file"]
    doc = _keys(_json_file(_file(ctx.root, name, f"{p}.file"), f"{p}.file"), ("states",), (), name)
    if not isinstance(doc["states"], list):
        raise SimError(f"{name}.states", MUST_BE_LIST)
    for s, state in enumerate(doc["states"]):
        sp = f"{name}.states[{s}]"
        st = _keys(state, ("ref", "samples"), (), sp)
        ctx.refs.append(_text(st["ref"], f"{sp}.ref"))
        if not isinstance(st["samples"], list) or not st["samples"]:
            raise SimError(f"{sp}.samples", MUST_BE_FULL_LIST)
        last = -math.inf
        for k, sample in enumerate(st["samples"]):
            if not isinstance(sample, list) or len(sample) != 2:
                raise SimError(f"{sp}.samples[{k}]", "must be [t, open]")
            t, value = _num(sample[0], f"{sp}.samples[{k}][0]"), _num(sample[1], f"{sp}.samples[{k}][1]")
            if t <= last or not 0 <= value <= 1:
                raise SimError(f"{sp}.samples[{k}]", "times increase and open is 0 to 1")
            last = t


def _check_series(ctx: _Reading, item: dict, p: str) -> None:
    _keys(item, ("id", "kind", "file"), (), p)
    name = item["file"]
    doc = _keys(_json_file(_file(ctx.root, name, f"{p}.file"), f"{p}.file"), ("series",), (), name)
    if not isinstance(doc["series"], list) or not doc["series"]:
        raise SimError(f"{name}.series", MUST_BE_FULL_LIST)
    for s, series in enumerate(doc["series"]):
        sp = f"{name}.series[{s}]"
        se = _keys(series, ("id", "quantity", "unit", "v"), ("at", "t"), sp)
        _match(se["id"], _ITEM_ID, f"{sp}.id", "a series id")
        _one_of(se["quantity"], QUANTITIES, f"{sp}.quantity")
        _text(se["unit"], f"{sp}.unit")
        want = len(se["t"]) if isinstance(se.get("t"), list) else ctx.frames
        if not isinstance(se["v"], list) or len(se["v"]) != want:
            raise SimError(f"{sp}.v", "needs one value per frame, or per time in t")
        for k, v in enumerate(se["v"]):
            if v is not None:
                _num(v, f"{sp}.v[{k}]")


def _check_events(ctx: _Reading, item: dict, p: str) -> None:
    _keys(item, ("id", "kind", "file"), (), p)
    target = _file(ctx.root, item["file"], f"{p}.file")
    for n, line in enumerate(target.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        where = f"{item['file']} line {n + 1}"
        try:
            event = json.loads(line)
        except ValueError as exc:
            raise SimError(where, f"is not JSON ({exc})") from exc
        ev = _keys(event, ("t", "kind", "text"), ("ref", "at"), where)
        if "at" in ev and not (isinstance(ev["at"], list) and len(ev["at"]) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in ev["at"])):
            raise SimError(f"{where}.at", "must be [x, y, z]")
        _num(ev["t"], f"{where}.t")
        _text(ev["kind"], f"{where}.kind")
        if not isinstance(ev["text"], str):
            raise SimError(f"{where}.text", "must be a string")
        if "ref" in ev:
            ctx.refs.append(_text(ev["ref"], f"{where}.ref"))


def _sample_owners(ctx: _Reading, item: dict, p: str, count: int) -> None:
    """The boxes samples are placed in: every sample has one owner, and the owners follow each other."""
    owners = _json_file(_file(ctx.root, item["owners"], f"{p}.owners"), f"{p}.owners")
    if not isinstance(owners, list) or not owners:
        raise SimError(f"{p}.owners", "must list the owners the samples are placed in")
    next_first = 0
    for i, owner in enumerate(owners):
        at = f"{p}.owners[{i}]"
        _keys(owner, ("ref", "globalId", "origin", "axes", "sizeM", "first", "count"), (), at)
        _text(owner["ref"], f"{at}.ref")
        for key in ("origin", "sizeM"):
            if not (isinstance(owner[key], list) and len(owner[key]) == 3):
                raise SimError(f"{at}.{key}", "must hold three numbers")
            for v in owner[key]:
                _num(v, f"{at}.{key}")
        if not (isinstance(owner["axes"], list) and len(owner["axes"]) == 3 and all(isinstance(a, list) and len(a) == 3 for a in owner["axes"])):
            raise SimError(f"{at}.axes", "must hold three directions")
        if _whole(owner["first"], f"{at}.first") != next_first:
            raise SimError(f"{at}.first", f"must be {next_first}: the owners' samples follow each other")
        next_first += _whole(owner["count"], f"{at}.count")
        if owner["ref"] != "model":
            ctx.refs.append(owner["ref"])
    if next_first != count:
        raise SimError(f"{p}.count", f"the owners hold {next_first} samples; the item says {count}")


def _check_samples(ctx: _Reading, item: dict, p: str) -> None:
    """Points with values (contract 1.1): each point in its owner's box, each value per frame."""
    _keys(item, ("id", "kind", "in", "owners", "count", "values"), (), p)
    _one_of(item["in"], ("space", "element"), f"{p}.in")
    count = _whole(item["count"], f"{p}.count")
    _sample_owners(ctx, item, p, count)
    if not isinstance(item["values"], list) or not item["values"]:
        raise SimError(f"{p}.values", MUST_BE_FULL_LIST)
    if count:
        points = read_npy(_file(ctx.root, f"{item['id']}/points.npy", f"{p} points"))
        if points.shape != (count, 3) or points.dtype != np.dtype("<u2"):
            raise SimError(f"{item['id']}/points.npy", f"is {points.dtype.str} {points.shape}; the record says <u2 {(count, 3)}")
    seen: set[str] = set()
    for n, value in enumerate(item["values"]):
        at = f"{p}.values[{n}]"
        _keys(value, ("id", "quantity", "unit", "range"), ("vector",), at)
        name = _match(value["id"], _ITEM_ID, f"{at}.id", "a value id")
        if name in seen:
            raise SimError(f"{at}.id", USED_TWICE)
        seen.add(name)
        _one_of(value["quantity"], QUANTITIES, f"{at}.quantity")
        _text(value["unit"], f"{at}.unit")
        vector = value.get("vector", False)
        if not isinstance(vector, bool):
            raise SimError(f"{at}.vector", "must be true or false")
        if not isinstance(value["range"], list) or len(value["range"]) != 2:
            raise SimError(f"{at}.range", "must be [min, max]")
        lo, hi = _num(value["range"][0], f"{at}.range[0]"), _num(value["range"][1], f"{at}.range[1]")
        shape = (count, 3) if vector else (count,)
        tol = 1e-5 * max(1.0, abs(lo), abs(hi))
        for frame in range(ctx.frames if count else 0):
            rel = f"{item['id']}/{name}/{frame:05d}{ctx.suffix}"
            data = read_npy(_file(ctx.root, rel, f"{at} frame {frame}"))
            if data.shape != shape or data.dtype != np.dtype("<f4"):
                raise SimError(rel, f"is {data.dtype.str} {data.shape}; the record says <f4 {shape}")
            held = np.linalg.norm(data.astype(np.float64), axis=-1) if vector else data.astype(np.float64)
            held = held[np.isfinite(held)]
            if len(held) and (held.min() < lo - tol or held.max() > hi + tol):
                raise SimError(f"{at}.range", f"frame {frame} holds {held.min():g} to {held.max():g}, outside {lo:g} to {hi:g}")


#: A cloud (1.11) has at most this many owners (an owner index is ``<u2``) and values.
CLOUD_OWNERS = 65_535
CLOUD_VALUES = 8
#: A cloud's value may not be named as one of its own files.
CLOUD_FILES = ("points", "owner")
#: A room's outline in a cloud holds this many points at most.
CLOUD_OUTLINE = 1024


def _cloud_owners(ctx: _Reading, item: dict, p: str) -> list[dict]:
    """A cloud's owners (1.11): rooms and elements, each a box in the model's frame; a room may carry its outline."""
    owners = _json_file(_file(ctx.root, item["owners"], f"{p}.owners"), f"{p}.owners")
    if not isinstance(owners, list) or not owners:
        raise SimError(f"{p}.owners", "must list the rooms and elements the points belong to")
    if len(owners) > CLOUD_OWNERS:
        raise SimError(f"{p}.owners", f"holds {len(owners)} owners; at most {CLOUD_OWNERS}")
    for i, owner in enumerate(owners):
        at = f"{p}.owners[{i}]"
        _keys(owner, ("ref", "globalId", "in", "origin", "axes", "sizeM"), ("outline",), at)
        _text(owner["ref"], f"{at}.ref")
        if owner["globalId"] is not None:
            _text(owner["globalId"], f"{at}.globalId")
        if owner["in"] == "model":
            raise SimError(f"{at}.in", "the whole model as an owner comes in a later version: rooms and elements only")
        kind = _one_of(owner["in"], ("space", "element"), f"{at}.in")
        if not (isinstance(owner["origin"], list) and len(owner["origin"]) == 3):
            raise SimError(f"{at}.origin", "must hold three numbers")
        for v in owner["origin"]:
            _num(v, f"{at}.origin")
        if not (isinstance(owner["sizeM"], list) and len(owner["sizeM"]) == 3):
            raise SimError(f"{at}.sizeM", "must hold three numbers")
        for v in owner["sizeM"]:
            if _num(v, f"{at}.sizeM") <= 0:
                raise SimError(f"{at}.sizeM", MUST_BE_ABOVE_0)
        if not (isinstance(owner["axes"], list) and len(owner["axes"]) == 3):
            raise SimError(f"{at}.axes", "must hold three directions")
        axes = np.array([_unit_vector(a, f"{at}.axes[{k}]") for k, a in enumerate(owner["axes"])])
        if np.abs(axes @ axes.T - np.eye(3)).max() > 1e-3:
            raise SimError(f"{at}.axes", "must be square to each other")
        if "outline" in owner:
            if kind != "space":
                raise SimError(f"{at}.outline", "only a room has an outline")
            outline = owner["outline"]
            if not isinstance(outline, list) or not 3 <= len(outline) <= CLOUD_OUTLINE:
                raise SimError(f"{at}.outline", f"must hold 3 to {CLOUD_OUTLINE} points [x, y]")
            for k, pt in enumerate(outline):
                if not (isinstance(pt, list) and len(pt) == 2):
                    raise SimError(f"{at}.outline[{k}]", "must be [x, y]")
                for v in pt:
                    _num(v, f"{at}.outline[{k}]")
        ctx.refs.append(owner["ref"])
    return owners


def _check_cloud(ctx: _Reading, item: dict, p: str) -> None:
    """Points per frame with values, for a picture (1.11). A frame with none of its files repeats the one before."""
    _keys(item, ("id", "kind", "owners", "values"), (), p)
    owners = _cloud_owners(ctx, item, p)
    if not isinstance(item["values"], list) or not item["values"]:
        raise SimError(f"{p}.values", MUST_BE_FULL_LIST)
    if len(item["values"]) > CLOUD_VALUES:
        raise SimError(f"{p}.values", f"holds {len(item['values'])} values; at most {CLOUD_VALUES}")
    values, seen = [], set()
    for n, value in enumerate(item["values"]):
        at = f"{p}.values[{n}]"
        _keys(value, ("id", "quantity", "unit", "range", "tolerance"), (), at)
        name = _match(value["id"], _ITEM_ID, f"{at}.id", "a value id")
        if name in CLOUD_FILES:
            raise SimError(f"{at}.id", f"'{name}' names one of the cloud's own files")
        if name in seen:
            raise SimError(f"{at}.id", USED_TWICE)
        seen.add(name)
        _one_of(value["quantity"], QUANTITIES, f"{at}.quantity")
        _text(value["unit"], f"{at}.unit")
        if not isinstance(value["range"], list) or len(value["range"]) != 2:
            raise SimError(f"{at}.range", "must be [min, max]")
        lo, hi = _num(value["range"][0], f"{at}.range[0]"), _num(value["range"][1], f"{at}.range[1]")
        if hi < lo:
            raise SimError(f"{at}.range", "must be [min, max] with min at most max")
        if _num(value["tolerance"], f"{at}.tolerance") < 0:
            raise SimError(f"{at}.tolerance", "must not be negative")
        values.append((name, lo, hi, at))
    base = item["id"]
    for frame in range(ctx.frames):
        names = ["points", "owner", *(v[0] for v in values)]
        rels = [f"{base}/{name}/{frame:05d}{ctx.suffix}" for name in names]
        there = [(ctx.root / rel).is_file() for rel in rels]
        if not any(there):
            if frame == 0:
                raise SimError(f"{p} frame 0", f"no such file: {rels[0]} (frame 0 always has its files)")
            continue                               # repeats the frame before it
        if not all(there):
            missing = [rel for rel, ok in zip(rels, there) if not ok]
            raise SimError(f"{p} frame {frame}", f"has some of its files but not {missing[0]}: a frame has all or none")
        points = read_npy(ctx.root / rels[0])
        if points.ndim != 2 or points.shape[1:] != (3,) or points.dtype != np.dtype("<u2"):
            raise SimError(rels[0], f"is {points.dtype.str} {points.shape}; the contract says <u2 (N, 3)")
        count = points.shape[0]
        owner = read_npy(ctx.root / rels[1])
        if owner.shape != (count,) or owner.dtype != np.dtype("<u2"):
            raise SimError(rels[1], f"is {owner.dtype.str} {owner.shape}; the points say <u2 {(count,)}")
        if count and int(owner.max()) >= len(owners):
            raise SimError(rels[1], f"names owner {int(owner.max())}; owners.json holds {len(owners)}")
        for (name, lo, hi, at), rel in zip(values, rels[2:]):
            data = read_npy(ctx.root / rel)
            if data.shape != (count,) or data.dtype != np.dtype("<f4"):
                raise SimError(rel, f"is {data.dtype.str} {data.shape}; the points say <f4 {(count,)}")
            held = data.astype(np.float64)
            if np.isinf(held).any():
                raise SimError(rel, "holds an infinite value (no data is NaN)")
            held = held[np.isfinite(held)]
            tol = 1e-5 * max(1.0, abs(lo), abs(hi))
            if len(held) and (held.min() < lo - tol or held.max() > hi + tol):
                raise SimError(f"{at}.range", f"frame {frame} holds {held.min():g} to {held.max():g}, outside {lo:g} to {hi:g}")


def _bent_elements(ctx: _Reading, item: dict, p: str) -> int:
    """The elements a displacement names, each with its rest axis; how many there are."""
    elements = _json_file(_file(ctx.root, item["elements"], f"{p}.elements"), f"{p}.elements")
    if not isinstance(elements, list) or not elements:
        raise SimError(f"{p}.elements", "must list the elements that bend")
    for i, e in enumerate(elements):
        at = f"{p}.elements[{i}]"
        _keys(e, ["globalId", "axis"], (), at)
        _text(e["globalId"], f"{at}.globalId")
        axis = e["axis"]
        if not (isinstance(axis, list) and len(axis) == 2 and all(isinstance(end, list) and len(end) == 3 for end in axis)):
            raise SimError(f"{at}.axis", "must be [[x, y, z], [x, y, z]]")
        ends = np.array([[_num(v, f"{at}.axis") for v in end] for end in axis])
        if float(np.linalg.norm(ends[1] - ends[0])) <= 0.0:
            raise SimError(f"{at}.axis", "must have a length")
        if e["globalId"] in ctx.broken:
            raise SimError(f"{ctx.broken[e['globalId']]}.elements", BENDS_AND_BREAKS)
        ctx.bent.add(e["globalId"])
        ctx.refs.append(e["globalId"])
    return len(elements)


def _check_displacement(ctx: _Reading, item: dict, p: str) -> None:
    """How elements bend (contract 1.1): per element, stations along its rest axis, each with a
    translation in metres and a rotation vector in radians."""
    _keys(item, ["id", "kind", "elements", "stations", "unit", "range"], (), p)
    stations = _whole(item["stations"], f"{p}.stations", 2)
    if stations > 64:
        raise SimError(f"{p}.stations", "must be at most 64")
    if item["unit"] != "m":
        raise SimError(f"{p}.unit", "displacements are in metres")
    if not isinstance(item["range"], list) or len(item["range"]) != 2:
        raise SimError(f"{p}.range", "must be [0, largest translation]")
    lo, hi = _num(item["range"][0], f"{p}.range[0]"), _num(item["range"][1], f"{p}.range[1]")
    if abs(lo) > 1e-12 or hi < 0.0:
        raise SimError(f"{p}.range", "must be [0, largest translation]: a length moved is never below zero")
    shape = (_bent_elements(ctx, item, p), stations, 6)
    tol = 1e-6 * max(1.0, hi)
    for frame in range(ctx.frames):
        rel = f"{item['id']}/{frame:05d}{ctx.suffix}"
        data = read_npy(_file(ctx.root, rel, f"{p} frame {frame}"))
        if data.shape != shape or data.dtype != np.dtype("<f4"):
            raise SimError(rel, f"is {data.dtype.str} {data.shape}; the record says <f4 {shape}")
        moved = np.linalg.norm(data[..., :3].astype(np.float64), axis=-1)
        if np.isinf(moved).any():
            raise SimError(f"{p}.range", f"frame {frame} moves a point an infinite distance")
        # NaN is skipped, not refused: a point with no position on this frame. Infinity is refused above.
        moved = moved[np.isfinite(moved)]
        if len(moved) and moved.max() > hi + tol:
            raise SimError(f"{p}.range", f"frame {frame} moves up to {moved.max():g} m, beyond {hi:g}")


def _unit_vector(v: Any, path: str) -> np.ndarray:
    if not isinstance(v, list) or len(v) != 3:
        raise SimError(path, "must be [x, y, z]")
    out = np.array([_num(c, path) for c in v])
    if abs(float(np.linalg.norm(out)) - 1.0) > 1e-3:
        raise SimError(path, "must be a unit vector")
    return out


def _diagram_elements(ctx: _Reading, item: dict, p: str) -> int:
    """The elements a diagram stands on, each with its rest axis and its two cross axes; how many there are."""
    elements = _json_file(_file(ctx.root, item["elements"], f"{p}.elements"), f"{p}.elements")
    if not isinstance(elements, list) or not elements:
        raise SimError(f"{p}.elements", "must list the elements the diagram stands on")
    for i, e in enumerate(elements):
        at = f"{p}.elements[{i}]"
        _keys(e, ["globalId", "axis", "y", "z"], (), at)
        _text(e["globalId"], f"{at}.globalId")
        axis = e["axis"]
        if not (isinstance(axis, list) and len(axis) == 2 and all(isinstance(end, list) and len(end) == 3 for end in axis)):
            raise SimError(f"{at}.axis", "must be [[x, y, z], [x, y, z]]")
        ends = np.array([[_num(v, f"{at}.axis") for v in end] for end in axis])
        length = float(np.linalg.norm(ends[1] - ends[0]))
        if length <= 0.0:
            raise SimError(f"{at}.axis", "must have a length")
        along, y, z = (ends[1] - ends[0]) / length, _unit_vector(e["y"], f"{at}.y"), _unit_vector(e["z"], f"{at}.z")
        if abs(float(y @ along)) > 1e-3:
            raise SimError(f"{at}.y", "must be square to the axis")
        if abs(float(z @ along)) > 1e-3 or abs(float(z @ y)) > 1e-3:
            raise SimError(f"{at}.z", "must be square to the axis and to y")
        ctx.refs.append(e["globalId"])
    return len(elements)


def _check_diagram(ctx: _Reading, item: dict, p: str) -> None:
    """Values along elements, drawn standing on each element's axis (contract 1.2)."""
    _keys(item, ["id", "kind", "elements", "stations", "values"], (), p)
    stations = _whole(item["stations"], f"{p}.stations", 2)
    if stations > 64:
        raise SimError(f"{p}.stations", "must be at most 64")
    if not isinstance(item["values"], list) or not item["values"]:
        raise SimError(f"{p}.values", MUST_BE_FULL_LIST)
    shape = (_diagram_elements(ctx, item, p), stations)
    seen: set[str] = set()
    for n, value in enumerate(item["values"]):
        at = f"{p}.values[{n}]"
        _keys(value, ("id", "quantity", "unit", "along", "side", "range"), (), at)
        name = _match(value["id"], _ITEM_ID, f"{at}.id", "a value id")
        if name in seen:
            raise SimError(f"{at}.id", USED_TWICE)
        seen.add(name)
        _one_of(value["quantity"], QUANTITIES, f"{at}.quantity")
        _text(value["unit"], f"{at}.unit")
        _one_of(value["along"], ("y", "z"), f"{at}.along")
        if isinstance(value["side"], bool) or value["side"] not in (1, -1):
            raise SimError(f"{at}.side", "must be 1 or -1")
        if not isinstance(value["range"], list) or len(value["range"]) != 2:
            raise SimError(f"{at}.range", "must be [min, max]")
        lo, hi = _num(value["range"][0], f"{at}.range[0]"), _num(value["range"][1], f"{at}.range[1]")
        if hi < lo:
            raise SimError(f"{at}.range", "must be [min, max]")
        tol = 1e-5 * max(1.0, abs(lo), abs(hi))
        for frame in range(ctx.frames):
            rel = f"{item['id']}/{name}/{frame:05d}{ctx.suffix}"
            data = read_npy(_file(ctx.root, rel, f"{at} frame {frame}"))
            if data.shape != shape or data.dtype != np.dtype("<f4"):
                raise SimError(rel, f"is {data.dtype.str} {data.shape}; the record says <f4 {shape}")
            held = data.astype(np.float64)
            held = held[np.isfinite(held)]
            if len(held) and (held.min() < lo - tol or held.max() > hi + tol):
                raise SimError(f"{at}.range", f"frame {frame} holds {held.min():g} to {held.max():g}, outside {lo:g} to {hi:g}")


BENDS_AND_BREAKS = "names an element a displacement of this result also names: version 1 does not bend and break one element"
MAX_PIECES, MAX_ELEMENT_PIECES, MAX_PIECE_PLANES = 4096, 256, 64


def _broken_elements(ctx: _Reading, item: dict, p: str) -> list[int]:
    """The pieces a fracture cuts its elements into (contract 1.10): each piece's appear frame, in row order."""
    elements = _json_file(_file(ctx.root, item["elements"], f"{p}.elements"), f"{p}.elements")
    if not isinstance(elements, list) or not elements:
        raise SimError(f"{p}.elements", "must list the elements that break")
    appears: list[int] = []
    for i, e in enumerate(elements):
        at = f"{p}.elements[{i}]"
        _keys(e, ["globalId", "pieces"], (), at)
        gid = _text(e["globalId"], f"{at}.globalId")
        if gid in ctx.bent:
            raise SimError(f"{p}.elements", BENDS_AND_BREAKS)
        if gid in ctx.broken:
            raise SimError(f"{at}.globalId", "names an element another piece list of this result already breaks")
        ctx.broken[gid] = p
        ctx.refs.append(gid)
        pieces = e["pieces"]
        if not isinstance(pieces, list) or not 1 <= len(pieces) <= MAX_ELEMENT_PIECES:
            raise SimError(f"{at}.pieces", f"must list 1 to {MAX_ELEMENT_PIECES} pieces")
        ids: set[str] = set()
        for k, pc in enumerate(pieces):
            pat = f"{at}.pieces[{k}]"
            _keys(pc, ["id", "appear", "pivot", "planes"], (), pat)
            pid = _match(pc["id"], _ITEM_ID, f"{pat}.id", "a piece id")
            if pid in ids:
                raise SimError(f"{pat}.id", USED_TWICE)
            ids.add(pid)
            appear = _whole(pc["appear"], f"{pat}.appear")
            if appear >= ctx.frames:
                raise SimError(f"{pat}.appear", f"must be a frame of the result (0 to {ctx.frames - 1})")
            if not isinstance(pc["pivot"], list) or len(pc["pivot"]) != 3:
                raise SimError(f"{pat}.pivot", "must be [x, y, z]")
            for v in pc["pivot"]:
                _num(v, f"{pat}.pivot")
            planes = pc["planes"]
            if not isinstance(planes, list) or not 1 <= len(planes) <= MAX_PIECE_PLANES:
                raise SimError(f"{pat}.planes", f"must list 1 to {MAX_PIECE_PLANES} planes")
            for n, plane in enumerate(planes):
                if not isinstance(plane, list) or len(plane) != 4:
                    raise SimError(f"{pat}.planes[{n}]", "must be [nx, ny, nz, d]")
                _unit_vector(plane[:3], f"{pat}.planes[{n}]")
                _num(plane[3], f"{pat}.planes[{n}]")
            appears.append(appear)
    return appears


def _check_fracture(ctx: _Reading, item: dict, p: str) -> None:
    """How elements break (contract 1.10): per piece and frame, the translation of its pivot in metres and
    a rotation vector in radians; a piece is at rest before its appear frame, NaN from then on is gone."""
    _keys(item, ["id", "kind", "elements", "pieces", "unit", "range"], (), p)
    count = _whole(item["pieces"], f"{p}.pieces", 1)
    if count > MAX_PIECES:
        raise SimError(f"{p}.pieces", f"must be at most {MAX_PIECES}")
    if item["unit"] != "m":
        raise SimError(f"{p}.unit", "translations are in metres")
    if not isinstance(item["range"], list) or len(item["range"]) != 2:
        raise SimError(f"{p}.range", "must be [0, largest translation]")
    lo, hi = _num(item["range"][0], f"{p}.range[0]"), _num(item["range"][1], f"{p}.range[1]")
    if abs(lo) > 1e-12 or hi < 0.0:
        raise SimError(f"{p}.range", "must be [0, largest translation]: a length moved is never below zero")
    appears = np.array(_broken_elements(ctx, item, p))
    if len(appears) != count:
        raise SimError(f"{p}.pieces", f"is {count}; the elements hold {len(appears)} pieces")
    tol = 1e-6 * max(1.0, hi)
    for frame in range(ctx.frames):
        rel = f"{item['id']}/{frame:05d}{ctx.suffix}"
        data = read_npy(_file(ctx.root, rel, f"{p} frame {frame}"))
        if data.shape != (count, 6) or data.dtype != np.dtype("<f4"):
            raise SimError(rel, f"is {data.dtype.str} {data.shape}; the record says <f4 {(count, 6)}")
        moved = np.linalg.norm(data[appears <= frame, :3].astype(np.float64), axis=-1)
        if np.isinf(moved).any():
            raise SimError(f"{p}.range", f"frame {frame} moves a point an infinite distance")
        # NaN is skipped, not refused: a point with no position on this frame. Infinity is refused above.
        moved = moved[np.isfinite(moved)]
        if len(moved) and moved.max() > hi + tol:
            raise SimError(f"{p}.range", f"frame {frame} moves a piece {moved.max():g} m, beyond {hi:g}")


_ITEM_CHECKS = {"field": _check_field, "vectors": _check_field, "displacement": _check_displacement,
                "diagram": _check_diagram, "fracture": _check_fracture,
                "samples": _check_samples, "cloud": _check_cloud,
                "paths": _check_paths, "states": _check_states,
                "series": _check_series, "events": _check_events}
