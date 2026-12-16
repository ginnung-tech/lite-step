"""A JSON Schema validator for the keyword subset the factor graph's contracts use (draft 2020-12).

No ``jsonschema`` dependency (as ``tools/project/cli.py`` checks its contract by hand). A keyword this module does
not know makes it raise, so it cannot pass a schema it does not understand. ``errors(schema, doc)`` lists every
way ``doc`` breaks ``schema``, each with its path; an empty list is a document the contract takes.
"""

from __future__ import annotations

import re

from typing import Any

_ANNOTATIONS = {"$schema", "$id", "title", "description", "$defs"}
_KNOWN = _ANNOTATIONS | {"$ref", "type", "enum", "const", "required", "additionalProperties", "properties", "items",
                         "minItems", "maxItems", "exclusiveMinimum", "minimum", "maximum", "minLength", "pattern", "allOf",
                         "oneOf", "not", "if", "then", "dependentRequired", "minProperties"}


def _is(kind: str, v: Any) -> bool:
    if kind == "object":
        return isinstance(v, dict)
    if kind == "array":
        return isinstance(v, list)
    if kind == "string":
        return isinstance(v, str)
    if kind == "boolean":
        return isinstance(v, bool)
    if kind == "null":
        return v is None
    if kind == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if kind == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    raise ValueError(f"schema type {kind!r} is not known here")


def _bounds(schema: dict, doc: float, path: str) -> list[str]:
    out = []
    if "exclusiveMinimum" in schema and doc <= schema["exclusiveMinimum"]:
        out.append(f"{path}: above {schema['exclusiveMinimum']}, not {doc}")
    if "minimum" in schema and doc < schema["minimum"]:
        out.append(f"{path}: at least {schema['minimum']}, not {doc}")
    if "maximum" in schema and doc > schema["maximum"]:
        out.append(f"{path}: at most {schema['maximum']}, not {doc}")
    return out


def _scalar(schema: dict, doc: Any, path: str) -> list[str]:
    out = []
    if "const" in schema and doc != schema["const"]:
        out.append(f"{path}: must be {schema['const']!r}, not {doc!r}")
    if "enum" in schema and doc not in schema["enum"]:
        out.append(f"{path}: one of {schema['enum']}, not {doc!r}")
    if _is("number", doc):
        out += _bounds(schema, doc, path)
    if isinstance(doc, str) and "minLength" in schema and len(doc) < schema["minLength"]:
        out.append(f"{path}: at least {schema['minLength']} characters")
    if isinstance(doc, str) and "pattern" in schema and not re.search(schema["pattern"], doc):
        out.append(f"{path}: {doc!r} does not match {schema['pattern']}")
    return out


def _array(schema: dict, doc: list, root: dict, path: str) -> list[str]:
    out = []
    if "minItems" in schema and len(doc) < schema["minItems"]:
        out.append(f"{path}: at least {schema['minItems']} items, not {len(doc)}")
    if "maxItems" in schema and len(doc) > schema["maxItems"]:
        out.append(f"{path}: at most {schema['maxItems']} items, not {len(doc)}")
    if "items" in schema:
        for i, v in enumerate(doc):
            out += errors(schema["items"], v, root=root, path=f"{path}[{i}]")
    return out


def _object(schema: dict, doc: dict, root: dict, path: str) -> list[str]:
    out = [f"{path}: {k!r} is required" for k in schema.get("required", []) if k not in doc]
    if "minProperties" in schema and len(doc) < schema["minProperties"]:
        out.append(f"{path}: at least {schema['minProperties']} entries")
    props, extra = schema.get("properties", {}), schema.get("additionalProperties")
    for k, v in doc.items():
        if k in props:
            out += errors(props[k], v, root=root, path=f"{path}.{k}")
        elif extra is False:
            out.append(f"{path}: {k!r} is not a field of the contract")
        elif isinstance(extra, dict):
            out += errors(extra, v, root=root, path=f"{path}.{k}")
    for k, needs in schema.get("dependentRequired", {}).items():
        if k in doc:
            out += [f"{path}: {k!r} needs {n!r}" for n in needs if n not in doc]
    return out


def _combined(schema: dict, doc: Any, root: dict, path: str) -> list[str]:
    out = []
    for sub in schema.get("allOf", []):
        out += errors(sub, doc, root=root, path=path)
    if "if" in schema and "then" in schema and not errors(schema["if"], doc, root=root, path=path):
        out += errors(schema["then"], doc, root=root, path=path)
    if "oneOf" in schema:
        n = sum(1 for sub in schema["oneOf"] if not errors(sub, doc, root=root, path=path))
        if n != 1:
            out.append(f"{path}: must match exactly one of {len(schema['oneOf'])} shapes, matches {n}")
    if "not" in schema and not errors(schema["not"], doc, root=root, path=path):
        out.append(f"{path}: must not match {schema['not']}")
    return out


def _ref(schema: dict, doc: Any, root: dict, path: str) -> list[str]:
    ref = schema["$ref"]
    if not ref.startswith("#/$defs/"):
        raise ValueError(f"{path}: only local $defs refs are known here, not {ref!r}")
    return errors(root["$defs"][ref[len("#/$defs/"):]], doc, root=root, path=path)


def errors(schema: dict | bool, doc: Any, *, root: dict | None = None, path: str = "$") -> list[str]:
    if isinstance(schema, bool):
        return [] if schema else [f"{path}: nothing is allowed here"]
    root = root if root is not None else schema
    unknown = set(schema) - _KNOWN
    if unknown:
        raise ValueError(f"{path}: schema keyword(s) {sorted(unknown)} not known to schema_lite")
    out = _ref(schema, doc, root, path) if "$ref" in schema else []
    if "type" in schema:
        kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is(k, doc) for k in kinds):
            return out + [f"{path}: a {' or '.join(kinds)}, not {type(doc).__name__}"]
    out += _scalar(schema, doc, path)
    if isinstance(doc, list):
        out += _array(schema, doc, root, path)
    if isinstance(doc, dict):
        out += _object(schema, doc, root, path)
    return out + _combined(schema, doc, root, path)
