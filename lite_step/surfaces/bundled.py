"""The textures shipped with Lite-STEP (``lite_step/assets/textures``).

Every model can use them without a lock entry; the compile copies the ones a
model uses beside the sidecar. This table is the machine-readable copy of
``lite_step/assets/textures/NOTICE.md``; a test holds the two together.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple, Optional

TEXTURES_DIR = Path(__file__).resolve().parent.parent / "assets" / "textures"

#: SPDX identifier of the licence of every bundled texture.
LICENCE = "CC0-1.0"

#: The one resolution the bundled files come in.
RESOLUTION = "1k"


class Provenance(NamedTuple):
    authors: tuple[str, ...]
    url: str


BUNDLED: dict[str, Provenance] = {
    "red_brick": Provenance(("Rob Tuytel",), "https://polyhaven.com/a/red_brick"),
    "worn_tile_floor": Provenance(("Rob Tuytel",), "https://polyhaven.com/a/worn_tile_floor"),
    "wooden_floor_02": Provenance(("Rob Tuytel",), "https://polyhaven.com/a/wooden_floor_02"),
    "coated_pine_02": Provenance(("Dimitrios Savva", "Rico Cilliers"),
                                 "https://polyhaven.com/a/coated_pine_02"),
    "gravel_concrete": Provenance(("Rob Tuytel",), "https://polyhaven.com/a/gravel_concrete"),
    "clean_pebbles": Provenance(("Rob Tuytel",), "https://polyhaven.com/a/clean_pebbles"),
    "blue_metal_plate": Provenance(("Rob Tuytel",), "https://polyhaven.com/a/blue_metal_plate"),
    "rusty_metal_04": Provenance(("Rob Tuytel",), "https://polyhaven.com/a/rusty_metal_04"),
    "wood_floor_worn": Provenance(("Dimitrios Savva",), "https://polyhaven.com/a/wood_floor_worn"),
}


def bundled_file(slug: str, kind: str) -> Optional[Path]:
    """The bundled file of one map of one texture, or ``None`` when it is not shipped."""
    if slug not in BUNDLED:
        return None
    for extension in ("jpg", "png"):
        candidate = TEXTURES_DIR / f"{slug}_{kind}_{RESOLUTION}.{extension}"
        if candidate.is_file():
            return candidate
    return None
