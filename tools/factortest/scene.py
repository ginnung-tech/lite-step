"""A test scene's spec, its generated assets and its ground truth (README "A run").

L0 is a marker board lying on a textured ground plane: ArUco markers on a white board, generated here with
OpenCV so the truth (every marker corner, in the project frame) is known exactly.

L1 is a building of two connected rectangular volumes (a scene spec with ``boxes``): a long low block and an
upright one against its end, as a church's nave and tower. Every wall and roof is a textured face with a pattern
that repeats nowhere. The truth is the blocks' corners.

L3 is a sphere sunk in the ground (a spec with ``sphere``): 30 to 70% of its height above ground, drawn per seed.
Its truth is its centre and radius, with points on it for the projection check.

L4 is two such spheres that run into each other (a spec with ``spheres``), one as large as a stadium dome (157 m
across), each with its own visible fraction.

L5 is a giant tube (a spec with ``tube``): one smooth freeform tube 210 to 225 m long (its chord ``lengthM`` 180 m) on a spline drawn per seed,
humped in and out of the ground, its head reared up (``tube.py``). Its truth is its centreline and its radius
along it.

Any scene may stand a figure "1" of known height beside the subject (``scaleFigure``: three blocks, the scale a
person can read off a photo) and light it with the sun of a place and a time (``sun.time`` with ``geo``; the
project's +Y is at compass bearing ``geo.headingDeg``). Both are facts the factor graph takes (``length``,
``sun_shadow``). L1 has no figure: its one scale is the tape.

**The noise the evidence states is applied** (``stated_noise``): the figure is built to its drawing within the
maker's tolerance it states (``scaleFigure.sigma``), and the photos' clock is off the stated time by a draw of the
clock's stated sigma (``handoff.clockSigmaS``). Both are drawn from the seed and recorded in the truth.

**Seeds** 0 to 2 are for calibration (``CALIBRATION_SEEDS``); a blind run takes 3 and up, a new one each time
(``next_blind_seed``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCENES = HERE / "scenes"
#: Seeds kept for calibrating the measuring tools; a blind run never uses them (the evaluation framework's rule).
CALIBRATION_SEEDS = (0, 1, 2)


def load(level: str, variant: str | None = None) -> dict:
    """The scene's spec. A scene with ``variants`` (L1) is resolved to one: its ``boxes`` are the variant's,
    and ``variant`` names it (the first variant when none is given)."""
    path = SCENES / f"{level}.json"
    if not path.is_file():
        raise FileNotFoundError(f"no test scene {level}: {path} does not exist")
    spec = json.loads(path.read_text(encoding="utf-8"))
    variants = spec.pop("variants", None)
    if variants is None:
        if variant:
            raise ValueError(f"test scene {level} has no variants")
        return spec
    name = variant or next(iter(variants))
    if name not in variants:
        raise ValueError(f"test scene {level} has no variant {name!r}: {', '.join(variants)}")
    return {**spec, **variants[name], "variant": name}


def has_boxes(spec: dict) -> bool:
    """A scene of solids (L1's blocks, L3's sphere), as against L0's marker board."""
    return "boxes" in spec or bool(spheres(spec)) or "tube" in spec


def spheres(spec: dict) -> list[dict]:
    """The scene's spheres: L4's ``spheres``, or L3's one ``sphere``."""
    if "spheres" in spec:
        return list(spec["spheres"])
    return [spec["sphere"]] if "sphere" in spec else []


def stated_noise(spec: dict, seed: int) -> dict:
    """What the evidence says is uncertain, drawn for ``seed``: how far the figure as built is off its drawing (per
    block, a size error on each axis with the stated tolerance ``scaleFigure.sigma``) and how far the photos' clock
    is off the stated time (``handoff.clockSigmaS``; the true time is the stated one plus this). Nothing for a scene
    that states neither."""
    out: dict = {}
    f = spec.get("scaleFigure")
    if f:
        rng = np.random.default_rng([50_000, seed])
        sd = float(f.get("sigma", 0.002))
        out["figureSizeErrorM"] = {n: [float(v) for v in rng.normal(0.0, sd, 3)] for n in ("stem", "foot", "flag")}
        out["figureSigmaM"] = sd
    if "time" in spec.get("sun", {}):
        sd = float(spec.get("handoff", {}).get("clockSigmaS", 60.0))
        out["clockOffsetS"] = float(np.random.default_rng([51_000, seed]).normal(0.0, sd))
        out["clockSigmaS"] = sd
    return out


def figure_boxes(spec: dict, seed: int | None = None) -> list[dict]:
    """The figure "1" as three blocks standing at ``scaleFigure.at``: a stem 0.2 m square and ``height`` tall, a
    foot 0.6 x 0.3 x 0.12 m and a flag 0.2 m long at the top, toward -X. Faces inside another block are left out;
    the blocks do not share a visible plane (the foot and flag are set back), so nothing fights for depth. One dark
    grey with no pattern: its corners are found by its outline and its shading.

    Without ``seed`` the figure is its drawing; with one it is as built for that seed (``stated_noise``): each
    block's far corner moved by its size errors, its near corner where the drawing has it."""
    f = spec.get("scaleFigure")
    if not f:
        return []
    x, y = f["at"]
    h = float(f["height"])
    k = float(f.get("scale", 1.0))  # every other size times k: L4's figure is 8 m tall, readable at 300 m
    pat = {"seed": 0, "wall": f.get("grey", 45), "roof": f.get("grey", 45), "shapesPerM2": 0, "uniform": True}
    rows = (("stem", [0.0, 0.0, 0.0], [0.2 * k, 0.2 * k, h], []),
            ("foot", [-0.2 * k, -0.05 * k, 0.0], [0.4 * k, 0.25 * k, 0.12 * k], []),
            ("flag", [-0.2 * k, 0.03 * k, h - 0.15 * k], [0.0, 0.17 * k, h - 0.03 * k], ["x+"]))
    err = stated_noise(spec, seed)["figureSizeErrorM"] if seed is not None else {}
    return [{"id": f"one{n}", "min": [x + lo[0], y + lo[1], lo[2]],
             "max": [x + hi[0] + d[0], y + hi[1] + d[1], hi[2] + d[2]],
             "pxPerMetre": 1, "omit": omit, "figure": True, "pattern": pat}
            for n, lo, hi, omit in rows for d in [err.get(n, (0.0, 0.0, 0.0))]]


def all_boxes(spec: dict, seed: int | None = None) -> list[dict]:
    """The scene's blocks and the figure (as built for ``seed``; as drawn without one)."""
    return list(spec.get("boxes", [])) + figure_boxes(spec, seed)


def figure_drawing(spec: dict) -> dict:
    """The figure as its maker would draw it: each block's corners in the figure's own frame (metres; origin at
    the stem's -X-Y foot, Z up, the flag toward -X). The handoff gives this; it is the figure's scale."""
    x, y = spec["scaleFigure"]["at"]
    return {"what": "a figure '1' standing on the ground, made of three blocks: a stem, a foot and a flag",
            "heightM": float(spec["scaleFigure"]["height"]),
            "blocks": [{"name": b["id"][3:], "min": [round(b["min"][0] - x, 4), round(b["min"][1] - y, 4),
                                                     b["min"][2]],
                        "max": [round(b["max"][0] - x, 4), round(b["max"][1] - y, 4), b["max"][2]]}
                       for b in figure_boxes(spec)]}


def sphere_truth(spec: dict, seed: int, i: int = 0) -> dict:
    """Sphere ``i`` for ``seed``: its id, centre, radius and the part of its height above ground (drawn from its
    ``visible``; each sphere its own draw, the first as L3 always drew it)."""
    sp = spheres(spec)[i]
    r = float(sp["radius"])
    lo, hi = sp["visible"]
    f = float(np.random.default_rng([40_000, seed] if i == 0 else [40_000, seed, i]).uniform(lo, hi))
    cx, cy = sp.get("centreXY", [0.0, 0.0])
    return {"id": sp["id"], "centre": np.array([cx, cy, r * (2 * f - 1)]), "radius": r, "visibleFraction": f}


def spheres_truth(spec: dict, seed: int) -> list[dict]:
    return [sphere_truth(spec, seed, i) for i in range(len(spheres(spec)))]


def sphere_points(spec: dict, seed: int) -> dict[str, np.ndarray]:
    """Points on each sphere for the projection check: its top and eight where it meets the ground (those inside
    another sphere are left out: nothing there to see)."""
    ts = spheres_truth(spec, seed)
    out = {}
    for t in ts:
        c, r, sid = t["centre"], t["radius"], t["id"]
        ring = float(np.sqrt(max(r * r - c[2] ** 2, 0.0)))
        pts = {f"{sid}top": c + [0.0, 0.0, r]}
        for k in range(8):
            a = 2 * np.pi * k / 8
            pts[f"{sid}g{k}"] = np.array([c[0] + ring * np.cos(a), c[1] + ring * np.sin(a), 0.0])
        out.update({n: p for n, p in pts.items()
                    if all(np.linalg.norm(p - o["centre"]) > o["radius"] for o in ts if o is not t)})
    return out


def sphere_image(spec: dict, path: Path, i: int = 0) -> Path:
    """Sphere ``i``'s picture, wrapped round it as an equirectangular map (``texturePx``, 2048 x 1024 unless
    given): the face pattern with no border, shapes per square metre of the sphere; plain for the uniform variant."""
    sp = spheres(spec)[i]
    area = 4 * np.pi * float(sp["radius"]) ** 2
    pat = sp["pattern"]
    return pattern_image({"id": sp["id"], "size": list(sp.get("texturePx", [2048, 1024])), "pxPerMetre": 1,
                          "pattern": {"seed": pat["seed"], "background": pat["background"],
                                      "shapes": int(pat.get("shapesPerM2", 0) * area), "border": False,
                                      "uniform": bool(pat.get("uniform"))}}, path)


def sun_light(spec: dict, clock_offset_s: float = 0.0) -> dict:
    """The sun the renderer draws: from ``sun.time`` plus ``clock_offset_s`` (the true time, when the photos' clock
    is off the stated one) at ``geo`` (azimuth and elevation, then Godot's light) or, for a spec without a time
    (L0), its ``pitch`` and ``yaw`` as given."""
    from tools.factorgraph import sun as SUN

    s = spec["sun"]
    if "time" not in s:
        return {"pitch": s["pitch"], "yaw": s["yaw"], "energy": s.get("energy", 1.0)}
    g = spec["geo"]
    az, el = SUN.position(g["latitude"], g["longitude"], s["time"], clock_offset_s)
    return {**SUN.godot_light(az, el, g.get("headingDeg", 0.0)), "energy": s.get("energy", 1.0),
            "azimuthDeg": az, "elevationDeg": el, "clockOffsetS": clock_offset_s}


# A box's faces: name, the axis its normal is on and its sign. Walls stand up (the picture's up is +Z); the roof's
# picture's up is +X. The floor stands on the ground and is never seen.
_FACES = (("x-", 0, -1), ("x+", 0, 1), ("y-", 1, -1), ("y+", 1, 1), ("z+", 2, 1))


def box_corners(box: dict) -> np.ndarray:
    """The eight corners of an axis-aligned box: corner k has x from bit 0, y from bit 1, z from bit 2 (0: min)."""
    lo, hi = np.asarray(box["min"], float), np.asarray(box["max"], float)
    return np.array([[(hi if k >> i & 1 else lo)[i] for i in range(3)] for k in range(8)])


def box_faces(spec: dict, seed: int | None = None) -> list[dict]:
    """Every face drawn: its id, size, centre, axes (``u`` the picture's right, ``v`` its up, ``n = u x v``
    outward), texels per metre and pattern. A face may be cut to a span (``spans``: a face where another block
    stands against it keeps only the part left in the open) or left out (``omit``)."""
    out = []
    for box in all_boxes(spec, seed):
        lo, hi = np.asarray(box["min"], float), np.asarray(box["max"], float)
        for f_i, (name, axis, sign) in enumerate(_FACES):
            if name in box.get("omit", []):
                continue
            n = np.zeros(3)
            n[axis] = sign
            v = np.array([0.0, 0.0, 1.0]) if axis != 2 else np.array([1.0, 0.0, 0.0])
            u = np.cross(v, n)
            a, b = lo.copy(), hi.copy()
            for ax, (s0, s1) in box.get("spans", {}).get(name, {}).items():
                i = "xyz".index(ax)
                a[i], b[i] = max(a[i], s0), min(b[i], s1)
            a[axis] = b[axis] = (hi if sign > 0 else lo)[axis]
            centre = (a + b) / 2
            size = [float(abs((b - a) @ u)), float(abs((b - a) @ v))]
            out.append({"id": f"{box['id']}-{name}", "size": size, "centre": centre.tolist(), "axes": (u, v, n),
                        "pxPerMetre": box["pxPerMetre"],
                        "pattern": {"seed": box["pattern"]["seed"] * 10 + f_i,
                                    "background": box["pattern"]["roof" if axis == 2 else "wall"],
                                    "shapes": int(box["pattern"]["shapesPerM2"] * size[0] * size[1]),
                                    "uniform": bool(box["pattern"].get("uniform"))}})
    return out


def scene_truth(spec: dict, scale: float = 1.0, seed: int = 0) -> dict[str, np.ndarray]:
    """Every true point of the scene: L0's marker corners, the blocks' corners (``<block>c<k>``, the figure's
    too, as built for ``seed``) and the sphere's points (its truth depends on ``seed``)."""
    if not has_boxes(spec):
        return truth_points(spec["board"], scale)
    out = {f"{b['id']}c{k}": p for b in all_boxes(spec, seed) for k, p in enumerate(box_corners(b))}
    out.update(sphere_points(spec, seed))
    if "tube" in spec:
        from tools.factortest import tube as W
        out.update(W.skin_points(spec["tube"], seed))
    return out


def subject_middle(spec: dict, seed: int = 0) -> np.ndarray:
    """Where the photos look: the middle of the subject on the ground (a figure beside it does not move it)."""
    if "tube" in spec:  # the middle of what stands above the ground (its shape is the seed's)
        from tools.factortest import tube as W
        o = W.outline(spec["tube"], seed)
        return np.array([*(o[:, :2].min(0) + o[:, :2].max(0)) / 2, 0.0])
    if spheres(spec):  # the middle of the spheres' footprint
        lo = np.min([np.subtract(s.get("centreXY", [0.0, 0.0]), s["radius"]) for s in spheres(spec)], 0)
        hi = np.max([np.add(s.get("centreXY", [0.0, 0.0]), s["radius"]) for s in spheres(spec)], 0)
        return np.array([*(lo + hi) / 2, 0.0])
    if has_boxes(spec):
        return np.array([*np.concatenate([box_corners(b) for b in spec["boxes"]])[:, :2].mean(0), 0.0])
    return np.zeros(3)


def subject_outline(spec: dict, seed: int = 0) -> np.ndarray:
    """What every planned photo must hold whole: the board's outline (L0), every block's corners (L1), the figure
    where a scene has one, or the sphere at its highest (its top at the most visible fraction, its widest ring on
    the ground)."""
    if not has_boxes(spec):
        W, H = board_size(spec["board"])
        return np.array([[-W / 2, -H / 2, 0], [W / 2, -H / 2, 0], [W / 2, H / 2, 0], [-W / 2, H / 2, 0]])
    parts = [box_corners(b) for b in all_boxes(spec, seed)]
    for sp in spheres(spec):
        r = float(sp["radius"])
        cx, cy = sp.get("centreXY", [0.0, 0.0])
        a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        parts.append(np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a), np.zeros(12)]))
        parts.append(np.array([[cx, cy, 2 * r * sp["visible"][1]]]))
    if "tube" in spec:
        from tools.factortest import tube as W
        parts.append(W.outline(spec["tube"], seed))
    return np.concatenate(parts)


def pattern_image(r: dict, path: Path) -> Path:
    """A face's picture: grey shapes of many sizes drawn from ``pattern.seed``, on its ``background`` grey with a dark
    border one twentieth of the short side wide, so its corners and its features are both there to find, and no
    part of it repeats another. Power-of-two in pixels each way (the renderer's mipmaps)."""
    import cv2

    if r["pattern"].get("uniform"):  # one grey, no border: a 4 x 4 picture stretched over the face
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), np.full((4, 4), int(r["pattern"]["background"]), np.uint8)):
            raise OSError(f"could not write {path}")
        return path
    ppm = r["pxPerMetre"]
    wpx, hpx = r["size"][0] * ppm, r["size"][1] * ppm
    for n, val in (("width", wpx), ("height", hpx)):
        if abs(val - round(val)) > 1e-9 or int(round(val)) & (int(round(val)) - 1):
            raise ValueError(f"face {r['id']}: its {n} is {val} px, it must be a whole power of two")
    wpx, hpx = int(round(wpx)), int(round(hpx))
    rng = np.random.default_rng(r["pattern"]["seed"])
    img = np.full((hpx, wpx), int(r["pattern"].get("background", 225)), np.uint8)
    for _ in range(int(r["pattern"].get("shapes", 220))):
        g = int(rng.integers(0, 200))
        x, y = int(rng.integers(0, wpx)), int(rng.integers(0, hpx))
        size = int(max(3, rng.lognormal(np.log(min(wpx, hpx) / 30), 0.7)))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), size, g, -1, cv2.LINE_AA)
        else:
            pts = (np.array([x, y]) + rng.normal(0, size, (int(rng.integers(3, 6)), 2))).astype(np.int32)
            cv2.fillPoly(img, [pts], g, cv2.LINE_AA)
    if r["pattern"].get("border", True):
        b = max(2, min(wpx, hpx) // 20)
        img[:b, :] = img[-b:, :] = 20
        img[:, :b] = img[:, -b:] = 20
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise OSError(f"could not write {path}")
    return path


#: scene keys read only after the render (noise, evidence, sensors): a change to them draws the same pictures
AFTER_RENDER = ("noise", "evidence", "seeds", "t1", "t2", "t3", "gnss", "sketch", "control", "scan")


def spec_hash(spec: dict) -> str:
    """The render cache's key of a scene: every key the pictures depend on (``AFTER_RENDER`` left out)."""
    drawn = {k: v for k, v in spec.items() if k not in AFTER_RENDER}
    return hashlib.sha256(json.dumps(drawn, sort_keys=True).encode()).hexdigest()[:12]


def board_size(b: dict) -> tuple[float, float]:
    w = b["cols"] * b["markerSize"] + (b["cols"] - 1) * b["gap"] + 2 * b["marginX"]
    h = b["rows"] * b["markerSize"] + (b["rows"] - 1) * b["gap"] + 2 * b["marginY"]
    return w, h


def print_scale(spec: dict, seed: int) -> float:
    """The real print's scale for ``seed``: the board is printed a little large or small, so that the marker's
    side is off by N(0, sizeSigma). The evidence states the nominal size and sizeSigma (one measurement of the
    print, shared by every marker); the truth carries the drawn error."""
    b = spec["board"]
    rng = np.random.default_rng([20_000, seed])
    return 1.0 + float(rng.normal(0.0, b["sizeSigma"] / b["markerSize"]))


def marker_origins(b: dict) -> dict[int, tuple[float, float]]:
    """Each printed marker's top-left corner, metres from the board's top-left corner (x right, y down the
    picture): the grid, less ``removed``, with ``offsets`` (``{id: [dx, dy]}`` in the project's x and y)."""
    s, g = b["markerSize"], b["gap"]
    removed = set(b.get("removed", []))
    offsets = {int(k): v for k, v in b.get("offsets", {}).items()}
    out = {}
    for r in range(b["rows"]):
        for c in range(b["cols"]):
            i = r * b["cols"] + c
            if i in removed:
                continue
            dx, dy = offsets.get(i, (0.0, 0.0))
            out[i] = (b["marginX"] + c * (s + g) + dx, b["marginY"] + r * (s + g) - dy)
    return out


def marker_corners(b: dict, scale: float = 1.0) -> dict[int, np.ndarray]:
    """Every marker's four corners in the project frame, in ArUco's order (top-left, top-right, bottom-right,
    bottom-left as printed: the board's top is the project's +Y). The board is centred on the origin; ``scale``
    is the print's (``print_scale``)."""
    W, H = board_size(b)
    s, z = b["markerSize"], b["height"]
    out = {}
    for i, (u, v) in marker_origins(b).items():
        x0, y0 = -W / 2 + u, H / 2 - v
        q = np.array([[x0, y0, z], [x0 + s, y0, z], [x0 + s, y0 - s, z], [x0, y0 - s, z]])
        q[:, :2] *= scale
        out[i] = q
    return out


def point_id(marker: int, corner: int) -> str:
    return f"m{marker}c{corner}"


def truth_points(b: dict, scale: float = 1.0) -> dict[str, np.ndarray]:
    return {point_id(m, k): p for m, cs in marker_corners(b, scale).items() for k, p in enumerate(cs)}


def board_image(b: dict, path: Path) -> Path:
    """The board as a PNG: white, with each marker at its place (pixel edges at the metric edges). The picture's
    size must be a power of two each way and every edge a whole texel, or the renderer's mipmaps shift edges."""
    import cv2

    W, H = board_size(b)
    ppm = b["pxPerMetre"]
    wpx, hpx = int(round(W * ppm)), int(round(H * ppm))
    for n, v in (("width", W * ppm), ("height", H * ppm)):
        if abs(v - round(v)) > 1e-9 or int(round(v)) & (int(round(v)) - 1):
            raise ValueError(f"board {n} is {v} px: it must be a whole power of two")
    img = np.full((hpx, wpx), 255, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, b["dictionary"]))
    side = int(round(b["markerSize"] * ppm))
    for i, (u, v) in marker_origins(b).items():
        u0, v0 = u * ppm, v * ppm
        if abs(u0 - round(u0)) > 1e-9 or abs(v0 - round(v0)) > 1e-9:
            raise ValueError(f"marker {i}: its edge is not on a whole texel")
        u0, v0 = int(round(u0)), int(round(v0))
        img[v0:v0 + side, u0:u0 + side] = cv2.aruco.generateImageMarker(d, i, side)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise OSError(f"could not write {path}")
    return path


def mip_chain(png: Path, out: Path) -> dict:
    """The board picture with every mipmap level averaged in linear light, as raw RGB8 levels one after another
    (Godot's ``Image.create_from_data`` layout). Godot's own ``generate_mipmaps`` averages the stored sRGB
    values, which moves a black-to-white edge at the coarse levels (about half a pixel in the photos)."""
    import cv2

    img = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(png)
    h, w = img.shape
    x = img.astype(np.float64) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    levels = []
    while True:
        enc = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
        g = np.clip(np.round(enc * 255.0), 0, 255).astype(np.uint8)
        levels.append(np.repeat(g[:, :, None], 3, axis=2).tobytes())
        if lin.shape == (1, 1):
            break
        hh, ww = max(1, lin.shape[0] // 2), max(1, lin.shape[1] // 2)
        lin = lin[:hh * 2 if lin.shape[0] > 1 else 1, :ww * 2 if lin.shape[1] > 1 else 1]
        lin = lin.reshape(hh, -1, ww, lin.shape[1] // ww).mean(axis=(1, 3))
    out.write_bytes(b"".join(levels))
    return {"width": w, "height": h, "levels": len(levels), "file": str(out)}


def control_points(spec: dict, seed: int) -> tuple[list[dict], list[dict]]:
    """Surveyed points (L0: chosen marker corners) with survey noise drawn from ``seed``: ``(used, held out)``.
    Which point is held out as the checkpoint rotates with the seed."""
    c = spec["control"]
    corners = marker_corners(spec["board"], print_scale(spec, seed))
    rng = np.random.default_rng(10_000 + seed)
    pts = []
    for m in c["markers"]:
        true = corners[m][c["corner"]]
        pts.append({"node": point_id(m, c["corner"]), "true": true,
                    "surveyed": true + rng.normal(0.0, c["sigma"], 3), "sigma": c["sigma"]})
    k = seed % len(pts)
    held = [pts[(k + i) % len(pts)] for i in range(c["checkpoints"])]
    used = [p for p in pts if p not in held]
    return used, held


def gnss_fixes(spec: dict, cameras: list[dict], seed: int, tier: str = "T0") -> dict:
    """E2: each photo's GNSS fix of its camera centre, noise drawn from ``seed``, as places on the earth
    (``{"origin": [lat, lon], "heading", "fixes": [{"photo", "lat", "lon", "h", "sigma": [e, n, u]}]}``). The project
    frame is the scene's: origin at ``geo`` (z = 0 there), +Y at compass ``gnss.heading``. At T4 the fix is a
    phone's (``gnss.phone``): one bias per seed shared by every photo, plus white noise, and the evidence states only
    ``phone.sigma`` per fix, as a phone does: the shared bias is what the honesty metrics are to catch."""
    from tools.factorgraph import place
    g = spec["gnss"]
    origin = [float(spec["geo"]["latitude"]), float(spec["geo"]["longitude"])]
    rng = np.random.default_rng([30_000, seed])
    if tier == "T4":
        ph = g["phone"]
        sigma = [float(v) for v in ph["sigma"]]
        bias, white = rng.normal(0.0, ph["bias"]), [float(v) for v in ph["white"]]
    else:
        sigma = [float(v) for v in g["sigma"]]
        bias, white = np.zeros(3), sigma
    fixes = []
    for c in cameras:
        lat, lon, h = place.from_project(np.asarray(c["centre"], float) + bias + rng.normal(0.0, white), origin,
                                         float(g["heading"]))
        fixes.append({"photo": c["id"], "lat": lat, "lon": lon, "h": h, "sigma": sigma})
    return {"origin": origin, "heading": float(g["heading"]), "fixes": fixes}


def scan_points(spec: dict, seed: int, tier: str = "T0") -> dict:
    """E3: one static scan, ``{"id", "R", "c" (its true pose, for the truth only), "points": [{"point", "p"}],
    "sigma"}``: every marker corner in the scanner's frame (x right, y down, z ahead, as a camera's), each off by the
    scanner's noise (``rangeSigma``; ``rangeSigmaT4`` at T4), drawn from the seed."""
    sc = spec["scan"]
    c = np.asarray(sc["at"], float)
    z = np.asarray(sc["lookAt"], float) - c
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    R = np.column_stack([x, np.cross(z, x), z])
    sigma = float(sc["rangeSigmaT4" if tier == "T4" else "rangeSigma"])
    rng = np.random.default_rng([50_000, seed])
    pts = truth_points(spec["board"], print_scale(spec, seed))
    return {"id": "scan/s1", "R": R, "c": c, "sigma": sigma,
            "points": [{"point": k, "p": (R.T @ (p - c) + rng.normal(0.0, sigma, 3)).tolist()}
                       for k, p in sorted(pts.items())]}


def sketch_dimensions(spec: dict, seed: int, tier: str = "T0") -> list[dict]:
    """E4: a sketch of the board's outline, ``[{"a", "b", "length", "sigma"}]`` between the outermost marker corners
    (its four sides and two diagonals), from the true print. Precise below T4 (``sketch.precise`` metres); at T4
    hand-drawn: each off by ``handDrawn.relative`` either way and ``handDrawn.missing`` of them not written, the
    sigma stated as ``sigmaRelative`` of the length."""
    sk = spec["sketch"]
    pts = truth_points(spec["board"], print_scale(spec, seed))
    xy = {k: v[:2] for k, v in pts.items()}
    hull = [min(xy, key=lambda k: sx * xy[k][0] + sy * xy[k][1]) for sx, sy in ((1, -1), (-1, -1), (-1, 1), (1, 1))]
    pairs = [(hull[i], hull[j]) for i in range(4) for j in range(i + 1, 4)]
    rng = np.random.default_rng([40_000, seed])
    out = []
    for a, b in pairs:
        true = float(np.linalg.norm(pts[a] - pts[b]))
        if tier == "T4":
            hd = sk["handDrawn"]
            off = rng.uniform(*hd["relative"]) * rng.choice([-1.0, 1.0])
            out.append({"a": a, "b": b, "length": true * (1.0 + off), "sigma": hd["sigmaRelative"] * true})
        else:
            out.append({"a": a, "b": b, "length": true + float(rng.normal(0.0, sk["precise"])),
                        "sigma": float(sk["precise"])})
    if tier == "T4":
        drop = set(rng.choice(len(out), size=int(sk["handDrawn"]["missing"]), replace=False).tolist())
        out = [d for i, d in enumerate(out) if i not in drop]
    return out


def blind_seeds_used(truth_root: Path, level: str) -> set[int]:
    """The seeds of ``level`` already handed over: every truth set under ``truth_root`` (``scene.json``'s level
    and seed)."""
    used = set()
    for f in Path(truth_root).glob("*/scene.json"):
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if (doc.get("spec") or {}).get("level") == level and isinstance(doc.get("seed"), int):
            used.add(doc["seed"])
    return used


def next_blind_seed(spec: dict, truth_root: Path) -> int:
    """The seed for the next blind run of the scene: the lowest of its seeds above the calibration seeds that no
    truth set under ``truth_root`` has used, so successive runs never see the same photos."""
    used = blind_seeds_used(truth_root, spec["level"])
    free = [s for s in spec["seeds"] if s not in CALIBRATION_SEEDS and s not in used]
    if not free:
        raise ValueError(f"{spec['level']}: every blind seed of {spec['seeds']} has been handed over "
                         f"({sorted(used)}); add seeds to scenes/{spec['level']}.json")
    return min(free)
