"""Noise tiers on clean renders (README "A run"; spec T0-T4). One render set serves every tier; each draw is
reproducible from its seed. Built so far: T0 (nothing) and T1 (Gaussian pixel noise, then JPEG)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

TIERS = ("T0", "T1")


def version(spec: dict) -> str:
    """The noisy photos' cache key: this file and the tier settings. A change to either makes new photos."""
    h = hashlib.sha256(Path(__file__).read_bytes())
    h.update(json.dumps(spec.get("t1"), sort_keys=True).encode())
    return h.hexdigest()[:10]


def apply(tier: str, spec: dict, src_dir: Path, images: list[str], seed: int, out_dir: Path) -> dict[str, Path]:
    """``{image name: path}`` of the photos at ``tier``. T0 is the render itself."""
    if tier == "T0":
        return {name: src_dir / name for name in images}
    if tier != "T1":
        raise ValueError(f"noise tier {tier} is not built yet (built: {', '.join(TIERS)})")
    import cv2

    cfg = spec["t1"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for i, name in enumerate(images):
        dst = out_dir / (Path(name).stem + ".jpg")
        if not dst.is_file():
            img = cv2.imread(str(src_dir / name), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(src_dir / name)
            rng = np.random.default_rng([seed, 1, i])
            noisy = np.clip(img.astype(np.float64) + rng.normal(0.0, cfg["pixelSigmaDN"], img.shape), 0, 255)
            if not cv2.imwrite(str(dst), noisy.round().astype(np.uint8),
                               [cv2.IMWRITE_JPEG_QUALITY, int(cfg["jpegQuality"])]):
                raise OSError(f"could not write {dst}")
        out[name] = dst
    return out
