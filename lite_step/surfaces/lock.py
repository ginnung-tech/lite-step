"""``model/textures/textures.lock.json``: the textures a project keeps (contract ``surfaces`` 1.0).

``lite-step textures add`` writes it; the compile reads it and never downloads. A
material whose registry surface names a slug listed here gets the lock's files
(every map the lock holds: colour, normals, ``arm``), each checked against its
sha256, instead of the bundled colour map.

Strict like the sidecar: an unknown key, a missing key or a wrong type is refused
with the dotted path of the field (:class:`LockError`).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError

VERSION = "1.0"
FILE_NAME = "textures.lock.json"
NOTICE_NAME = "NOTICE.md"

MapKind = Literal["diff", "nor_gl", "arm", "disp"]
Resolution = Literal["1k", "2k", "4k"]
MAP_KINDS: tuple[str, ...] = ("diff", "nor_gl", "arm", "disp")
RESOLUTIONS: tuple[str, ...] = ("1k", "2k", "4k")

_SLUG = re.compile(r"^[a-z0-9_]+$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DRIVE = re.compile(r"^[A-Za-z]:")


class LockError(ValueError):
    """A lock a reader must refuse. ``path`` is the dotted path of the field."""

    def __init__(self, path: str, reason: str):
        super().__init__(f"{path}: {reason}" if path else reason)
        self.path = path
        self.reason = reason


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class LockFile(_Strict):
    path: str
    sha256: str
    bytes: int


class Asset(_Strict):
    source: Literal["polyhaven", "file"]
    size_mm: tuple[int, int] = Field(alias="sizeMm")
    files: dict[MapKind, dict[Resolution, LockFile]]
    licence: str
    authors: Optional[list[str]] = None
    url: Optional[str] = None
    added: str


class Lock(_Strict):
    textures: Literal["1.0"]
    assets: dict[str, Asset]


def _dotted(loc: tuple) -> str:
    return ".".join(str(part) for part in loc if part != "[key]")


def _check_rules(doc: Lock) -> None:
    for slug, asset in doc.assets.items():
        at = f"assets.{slug}"
        if not _SLUG.fullmatch(slug):
            raise LockError(at, "an asset key is a slug ([a-z0-9_]+)")
        if not (asset.size_mm[0] > 0 and asset.size_mm[1] > 0):
            raise LockError(f"{at}.sizeMm", "must be two positive integers")
        if "diff" not in asset.files:
            raise LockError(f"{at}.files", "the diff map is required")
        if not _DATE.fullmatch(asset.added):
            raise LockError(f"{at}.added", "must be a date, YYYY-MM-DD")
        if not asset.licence:
            raise LockError(f"{at}.licence", "is required")
        if asset.source == "polyhaven":
            if not asset.authors:
                raise LockError(f"{at}.authors", "required for source 'polyhaven'")
            if not asset.url:
                raise LockError(f"{at}.url", "required for source 'polyhaven'")
        for kind, by_resolution in asset.files.items():
            if not by_resolution:
                raise LockError(f"{at}.files.{kind}", "lists no resolution")
            for resolution, file in by_resolution.items():
                here = f"{at}.files.{kind}.{resolution}"
                parts = file.path.split("/")
                if (not file.path or file.path.startswith("/") or "\\" in file.path
                        or _DRIVE.match(file.path) or ".." in parts or "" in parts):
                    raise LockError(f"{here}.path",
                                    "must be relative to the textures folder, forward slashes, no '..'")
                if not _SHA256.fullmatch(file.sha256):
                    raise LockError(f"{here}.sha256", "must be 64 lower-case hex digits")
                if file.bytes <= 0:
                    raise LockError(f"{here}.bytes", "must be positive")


def loads(text: Union[str, bytes]) -> Lock:
    """Parse and check a lock. Raises :class:`LockError` naming the field."""
    try:
        doc = Lock.model_validate_json(text)
    except ValidationError as exc:
        first = exc.errors()[0]
        raise LockError(_dotted(first["loc"]), first["msg"]) from None
    _check_rules(doc)
    return doc


def load(path: Union[str, Path]) -> Lock:
    return loads(Path(path).read_bytes())


def dumps(doc: Union[Lock, dict]) -> str:
    """The lock as JSON text (LF, one trailing newline, assets sorted). Checked first."""
    if isinstance(doc, dict):
        doc = loads(json.dumps(doc))
    else:
        _check_rules(doc)
    data = doc.model_dump(mode="json", by_alias=True, exclude_none=True)
    data["assets"] = {slug: data["assets"][slug] for slug in sorted(data["assets"])}
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def dump(doc: Union[Lock, dict], path: Union[str, Path]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(dumps(doc), encoding="utf-8", newline="\n")
    partial.replace(path)
    return path


def empty() -> Lock:
    return Lock(textures=VERSION, assets={})


def asset_files(textures_dir: Path, slug: str, asset: Asset) -> tuple[dict[str, dict[str, Path]], list[str]]:
    """The asset's files that are present and hash as the lock says:
    ``({kind: {resolution: path}}, [why each other file was left out])``."""
    found: dict[str, dict[str, Path]] = {}
    problems: list[str] = []
    for kind, by_resolution in asset.files.items():
        for resolution, file in by_resolution.items():
            absolute = textures_dir.joinpath(*file.path.split("/"))
            if not absolute.is_file():
                problems.append(f"{kind} {resolution}: missing file {file.path}")
                continue
            if hashlib.sha256(absolute.read_bytes()).hexdigest() != file.sha256:
                problems.append(f"{kind} {resolution}: {file.path} does not match its sha256")
                continue
            found.setdefault(kind, {})[resolution] = absolute
    return found, problems
