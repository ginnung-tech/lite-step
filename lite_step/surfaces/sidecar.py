"""``<ifc stem>.surfaces.json``: the strict reader and writer (contract ``surfaces`` 1.1).

``1.1`` adds ``materials.<name>.vary``. A writer writes the lowest version that
holds the document (``1.0`` when no material varies), so a reader of 1.0 still
reads every sidecar that does not need 1.1; a ``1.0`` document with ``vary`` is
refused.

A reader refuses an unknown key anywhere, a missing key and a wrong type, and
names the dotted path of the offending field: ``SidecarError.path``, for example
``textures.red_brick.files.diff.1k.sha256``.

Two layers, so every refusal has an exact path: the Pydantic models hold shapes
and types; :func:`_check_rules` holds the rules that relate one field to another.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError

VERSION = "1.1"
VERSIONS = ("1.0", "1.1")

MapKind = Literal["diff", "nor_gl", "arm", "disp"]
Resolution = Literal["1k", "2k", "4k"]
Grain = Literal["u", "v", "none"]
LayName = Literal["axis", "run", "fall", "span", "world"]
RepeatKind = Literal["plain", "row_offset", "random_offset", "stochastic", "per_unit"]
Axes = Literal["none", "u", "v", "uv"]

_SLUG = re.compile(r"^[a-z0-9_]+$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GLOBAL_ID = re.compile(r"^[0-9A-Za-z_$]{22}$")
_DRIVE = re.compile(r"^[A-Za-z]:")
_TOLERANCE = 1e-6


class SidecarError(ValueError):
    """A sidecar a reader must refuse. ``path`` is the dotted path of the field."""

    def __init__(self, path: str, reason: str):
        super().__init__(f"{path}: {reason}" if path else reason)
        self.path = path
        self.reason = reason


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class TextureFile(_Strict):
    path: str
    sha256: str


class Texture(_Strict):
    source: Literal["polyhaven", "file"]
    files: dict[MapKind, dict[Resolution, TextureFile]]
    licence: str
    authors: Optional[list[str]] = None
    url: Optional[str] = None


class Repeat(_Strict):
    kind: RepeatKind
    fraction: Optional[tuple[int, int]] = None


class Vary(_Strict):
    """Per element (1.1): an offset and a mirror of the image, seeded by the GlobalId."""
    offset: Axes
    flip: Axes


class SurfaceMaterial(_Strict):
    texture: str
    size_mm: tuple[int, int] = Field(alias="sizeMm")
    grain: Grain
    repeat: Repeat
    roughness: float = Field(ge=0.0, le=1.0)
    metallic: float = Field(ge=0.0, le=1.0)
    vary: Optional[Vary] = None


class ElementLay(_Strict):
    """Where one material lies on one element: a frame (``origin``, ``u``, ``v``),
    or for ``lay: "axis"`` a ``path`` with ``v`` across it."""
    lay: LayName
    origin: Optional[tuple[int, int, int]] = None
    u: Optional[tuple[float, float, float]] = None
    v: tuple[float, float, float]
    path: Optional[list[tuple[int, int, int]]] = None


class Sidecar(_Strict):
    surfaces: Literal["1.0", "1.1"]
    frame: Literal["z-up"]
    units: Literal["mm"]
    textures: dict[str, Texture]
    materials: dict[str, SurfaceMaterial]
    elements: dict[str, dict[str, ElementLay]]


def _dotted(loc: tuple) -> str:
    # Pydantic marks a refused mapping key with a trailing "[key]"; the path of
    # a refused key is the key itself.
    return ".".join(str(part) for part in loc if part != "[key]")


def _norm(vec: tuple[float, float, float]) -> float:
    return math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])


def _check_rules(doc: Sidecar) -> None:
    for slug, texture in doc.textures.items():
        at = f"textures.{slug}"
        if not _SLUG.fullmatch(slug):
            raise SidecarError(at, "a texture key is a slug ([a-z0-9_]+)")
        if "diff" not in texture.files:
            raise SidecarError(f"{at}.files", "the diff map is required")
        for kind, by_resolution in texture.files.items():
            if not by_resolution:
                raise SidecarError(f"{at}.files.{kind}", "lists no resolution")
            for resolution, file in by_resolution.items():
                here = f"{at}.files.{kind}.{resolution}"
                parts = file.path.split("/")
                if (not file.path or file.path.startswith("/") or "\\" in file.path
                        or _DRIVE.match(file.path) or ".." in parts or "" in parts):
                    raise SidecarError(
                        f"{here}.path",
                        "must be relative to the sidecar, forward slashes, no '..'")
                if not _SHA256.fullmatch(file.sha256):
                    raise SidecarError(f"{here}.sha256", "must be 64 lower-case hex digits")
        if texture.source == "polyhaven":
            if not texture.authors:
                raise SidecarError(f"{at}.authors", "required for source 'polyhaven'")
            if not texture.url:
                raise SidecarError(f"{at}.url", "required for source 'polyhaven'")

    for name, material in doc.materials.items():
        at = f"materials.{name}"
        if material.texture not in doc.textures:
            raise SidecarError(f"{at}.texture",
                               f"names texture {material.texture!r}, which is not listed")
        if not (material.size_mm[0] > 0 and material.size_mm[1] > 0):
            raise SidecarError(f"{at}.sizeMm", "must be two positive integers")
        repeat = material.repeat
        if repeat.kind == "row_offset":
            if repeat.fraction is None:
                raise SidecarError(f"{at}.repeat.fraction", "row_offset needs a fraction")
            num, den = repeat.fraction
            if not 0 < num < den:
                raise SidecarError(f"{at}.repeat.fraction",
                                   "must be two positive integers with num < den")
        elif repeat.fraction is not None:
            raise SidecarError(f"{at}.repeat.fraction",
                               f"repeat kind {repeat.kind!r} takes no fraction")
        if material.vary is not None:
            if doc.surfaces == "1.0":
                raise SidecarError(f"{at}.vary", "vary needs surfaces 1.1")
            if material.vary.offset == "none" and material.vary.flip == "none":
                raise SidecarError(f"{at}.vary", "varies nothing; leave it out")
            if repeat.kind == "per_unit":
                raise SidecarError(f"{at}.vary",
                                   "per_unit already offsets each element; use one of the two")

    for global_id, by_material in doc.elements.items():
        if not _GLOBAL_ID.fullmatch(global_id):
            raise SidecarError(f"elements.{global_id}", "a GlobalId is 22 characters")
        for name, lay in by_material.items():
            at = f"elements.{global_id}.{name}"
            if name not in doc.materials:
                raise SidecarError(at, f"material {name!r} is not in materials")
            if lay.lay == "axis":
                for field in ("origin", "u"):
                    if getattr(lay, field) is not None:
                        raise SidecarError(f"{at}.{field}",
                                           "an axis lay has a path and v, not a frame")
                if lay.path is None:
                    raise SidecarError(f"{at}.path", "an axis lay needs a path")
            else:
                if lay.path is not None:
                    raise SidecarError(f"{at}.path", f"a {lay.lay} lay has a frame, not a path")
                for field in ("origin", "u"):
                    if getattr(lay, field) is None:
                        raise SidecarError(f"{at}.{field}", f"a {lay.lay} lay needs {field}")
            if lay.path is not None and len(lay.path) < 2:
                raise SidecarError(f"{at}.path", "a path has two or more points")
            if lay.path is not None and any(a == b for a, b in zip(lay.path, lay.path[1:])):
                raise SidecarError(f"{at}.path", "two neighbouring points are the same")
            if lay.u is not None and abs(_norm(lay.u) - 1.0) > _TOLERANCE:
                raise SidecarError(f"{at}.u", "must be a unit vector")
            if abs(_norm(lay.v) - 1.0) > _TOLERANCE:
                raise SidecarError(f"{at}.v", "must be a unit vector")
            if lay.path is not None:
                for a, b in zip(lay.path, lay.path[1:]):
                    seg = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
                    along = (seg[0] * lay.v[0] + seg[1] * lay.v[1] + seg[2] * lay.v[2]) / _norm(seg)
                    if abs(along) > 1.0 - _TOLERANCE:
                        raise SidecarError(f"{at}.v", "runs along a segment of the path, not across it")
            if lay.u is not None:
                across = lay.u[0] * lay.v[0] + lay.u[1] * lay.v[1] + lay.u[2] * lay.v[2]
                if abs(across) > _TOLERANCE:
                    raise SidecarError(f"{at}.v", "u and v must be perpendicular")


def minimum_version(data: dict) -> str:
    """The lowest version that holds ``data`` (a dumped document)."""
    if any("vary" in m for m in data.get("materials", {}).values()):
        return "1.1"
    return "1.0"


def loads(text: Union[str, bytes]) -> Sidecar:
    """Parse and check a sidecar. Raises :class:`SidecarError` naming the field."""
    try:
        doc = Sidecar.model_validate_json(text)
    except ValidationError as exc:
        first = exc.errors()[0]
        raise SidecarError(_dotted(first["loc"]), first["msg"]) from None
    _check_rules(doc)
    return doc


def load(path: Union[str, Path]) -> Sidecar:
    """Read ``<ifc stem>.surfaces.json``. Raises :class:`SidecarError` naming the
    dotted path of the first field that breaks the contract."""
    return loads(Path(path).read_bytes())


def dumps(doc: Union[Sidecar, dict]) -> str:
    """The sidecar as JSON text (LF, one trailing newline). The document is
    checked first, so nothing a reader would refuse is ever written."""
    if isinstance(doc, dict):
        doc = loads(json.dumps(doc))
    else:
        _check_rules(doc)
    data = doc.model_dump(mode="json", by_alias=True, exclude_none=True)
    data["surfaces"] = minimum_version(data)
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def dump(doc: Union[Sidecar, dict], path: Union[str, Path]) -> Path:
    """Write the sidecar: UTF-8, LF."""
    path = Path(path)
    path.write_text(dumps(doc), encoding="utf-8", newline="\n")
    return path
