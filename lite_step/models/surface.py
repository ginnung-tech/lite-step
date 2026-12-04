"""Surface models: the picture a material shows and how it lies (contract ``surfaces`` 1.1).

``Surface`` and ``Repeat`` are registry facts (``MaterialDef.surface``); ``Lay`` is the
per-element override on a ``Material`` selection. They live here, below both the
registries and ``lite_step.models.material``, so each can import them without a cycle;
``lite_step.materials.dk`` re-exports them.

Strict and frozen like the rest of the registry: integer millimetres, integer
centidegrees, unknown keys refused.
"""
from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, model_validator

MapKind = Literal["diff", "nor_gl", "arm", "disp"]
Grain = Literal["u", "v", "none"]
LayWord = Literal["auto", "axis", "run", "fall", "span", "world"]
RepeatKind = Literal["plain", "row_offset", "random_offset", "stochastic", "per_unit"]
Axes = Literal["none", "u", "v", "uv"]

#: A texture slug: the folder and file-name stem of an asset, and the key of the
#: sidecar's ``textures`` map.
SLUG = re.compile(r"^[a-z0-9_]+$")


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class Repeat(_Strict):
    """How the image repeats. A closed list, told apart by ``kind``.

    ``fraction`` belongs to ``row_offset`` alone: ``(1, 2)`` is a half bond.
    """
    kind: RepeatKind
    fraction: Optional[tuple[int, int]] = None

    @model_validator(mode="after")
    def _fraction_for_row_offset(self) -> "Repeat":
        if self.kind == "row_offset":
            if self.fraction is None:
                raise ValueError("repeat kind 'row_offset' needs fraction=(num, den)")
            num, den = self.fraction
            if not 0 < num < den:
                raise ValueError(f"repeat fraction {self.fraction} must be two positive "
                                 f"integers with num < den")
        elif self.fraction is not None:
            raise ValueError(f"repeat kind {self.kind!r} takes no fraction")
        return self


class Vary(_Strict):
    """Each element shows the image somewhere else (surfaces 1.1): an ``offset`` along
    the image axes named and a mirror (``flip``) on the axes named, chosen from the
    element's GlobalId, so neighbouring logs never show the same knot at the same
    place and two builds give the same picture.

    Name only the axes the image allows: a coursed image (brick, tile) moves along
    its courses (``offset="u"``) and keeps its bed joints where the lay puts them;
    a grain may mirror either way.
    """
    offset: Axes = "uv"
    flip: Axes = "none"

    @model_validator(mode="after")
    def _varies_something(self) -> "Vary":
        if self.offset == "none" and self.flip == "none":
            raise ValueError("Vary(offset='none', flip='none') varies nothing; leave it out")
        return self


class Lay(_Strict):
    """A turn and a shift of the lay on ONE element, for when the default is wrong.

    ``turn_cdeg`` turns the frame about the face normal (centidegrees);
    ``shift_mm`` moves the pattern's origin along the turned (u, v).

    ``path_mm`` is for an element whose geometry does not say where its axis is: a
    freeform ``Mesh`` such as a log. The element states the axis itself, as two or
    more points in its own coordinates (integer mm), and the material lies along
    it (``axis``). It cannot be combined with a turn or a shift: a path has no
    face normal to turn about.
    """
    turn_cdeg: int = 0
    shift_mm: tuple[int, int] = (0, 0)
    path_mm: Optional[tuple[tuple[int, int, int], ...]] = None

    @model_validator(mode="after")
    def _a_path_stands_alone(self) -> "Lay":
        if self.path_mm is None:
            return self
        if len(self.path_mm) < 2:
            raise ValueError("Lay(path_mm=) needs two or more points")
        if any(a == b for a, b in zip(self.path_mm, self.path_mm[1:])):
            raise ValueError("Lay(path_mm=): two neighbouring points are the same")
        if self.turn_cdeg or any(self.shift_mm):
            raise ValueError("Lay(path_mm=) takes no turn_cdeg or shift_mm")
        return self


class Surface(_Strict):
    """Facts about the picture of a material.

    One source of scale: ``size_mm`` (the real size of ONE image repeat, ``(u, v)``)
    or ``units_in_image`` (``(columns, rows)`` of the product's module the image
    shows; the size then follows the material's own geometry facts). Both together
    is a construction error. With neither, the material has no real size and
    compiles flat, with a warning.
    """
    asset: str
    source: Literal["polyhaven", "file"] = "polyhaven"
    size_mm: Optional[tuple[int, int]] = None
    units_in_image: Optional[tuple[int, int]] = None
    grain: Grain = "none"
    repeat: Repeat = Repeat(kind="plain")
    lay: LayWord = "auto"
    maps: tuple[MapKind, ...] = ("diff",)
    vary: Optional[Vary] = None

    @model_validator(mode="after")
    def _one_source_of_scale(self) -> "Surface":
        if not SLUG.match(self.asset):
            raise ValueError(f"surface asset {self.asset!r} is not a slug ([a-z0-9_]+)")
        if self.size_mm is not None and self.units_in_image is not None:
            raise ValueError(
                f"surface {self.asset!r}: size_mm and units_in_image are two sources "
                f"of one size; give one")
        for name in ("size_mm", "units_in_image"):
            value = getattr(self, name)
            if value is not None and not (value[0] > 0 and value[1] > 0):
                raise ValueError(f"surface {self.asset!r}: {name} {value} must be positive")
        if "diff" not in self.maps:
            raise ValueError(f"surface {self.asset!r}: maps must include 'diff'")
        if len(set(self.maps)) != len(self.maps):
            raise ValueError(f"surface {self.asset!r}: maps repeats a kind")
        if self.vary is not None and self.repeat.kind == "per_unit":
            raise ValueError(f"surface {self.asset!r}: per_unit already offsets each element; "
                             f"give vary or per_unit, not both")
        return self

    def size_from(self, geometry: object) -> Optional[tuple[int, int]]:
        """The real size of one repeat for a material with this ``geometry``.

        ``None`` when the surface states no size. Raises ``ValueError`` naming the
        missing geometry facts when ``units_in_image`` cannot be derived.
        """
        if self.units_in_image is None:
            return self.size_mm
        columns, rows = self.units_in_image
        module_length = getattr(geometry, "module_length_mm", None)
        module = getattr(geometry, "masonry_module", None)
        missing = [name for name, value in (("geometry.module_length_mm", module_length),
                                            ("geometry.masonry_module", module))
                   if value is None]
        if missing:
            raise ValueError(
                f"surface {self.asset!r}: units_in_image needs {' and '.join(missing)} "
                f"on the material")
        facts = {"geometry.module_length_mm": module_length,
                 "geometry.masonry_module.module_height_mm": module.module_height_mm,
                 "geometry.masonry_module.courses_per_module": module.courses_per_module}
        bad = [name for name, value in facts.items() if value <= 0]
        if bad or columns <= 0 or rows <= 0:
            raise ValueError(
                f"surface {self.asset!r}: units_in_image needs positive numbers "
                f"({', '.join(bad) or 'units_in_image'} is not)")
        height = rows * module.module_height_mm
        if height % module.courses_per_module:
            raise ValueError(
                f"surface {self.asset!r}: units_in_image rows={rows} gives "
                f"{height}/{module.courses_per_module} mm, not a whole millimetre; "
                f"use a multiple of courses_per_module")
        return (columns * module_length, height // module.courses_per_module)


def slug_of_texture(file_name: str) -> str:
    """``red_brick_diff_1k.jpg`` -> ``red_brick``: the name before ``_diff_``."""
    stem = file_name.rsplit(".", 1)[0]
    return stem.split("_diff_", 1)[0]
