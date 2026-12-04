"""``lite-step textures``: a project's own textures, from Poly Haven (contract ``surfaces`` 1.0).

    lite-step textures add red_brick [--res 1k,2k] [--maps diff,nor_gl,arm] [--size-mm 1400,1400]
    lite-step textures check

``add`` asks Poly Haven's public API (https://api.polyhaven.com) for one texture set, downloads
the colour map and, beside it, the normal map (``nor_gl``, OpenGL convention) and the ``arm`` map
(ambient occlusion, roughness, metalness in R, G, B), checks each file against the size and md5
the API states, and writes:

    model/textures/<slug>/<slug>_<map>_<res>.jpg
    model/textures/textures.lock.json     sizeMm, sha256 and bytes per file, authors, licence, URL
    model/textures/NOTICE.md              where each texture comes from

The real size of one repeat is the asset's ``dimensions`` (millimetres, as Poly Haven states it).
An asset that states none is refused unless ``--size-mm`` gives it. A compile reads the lock and
never downloads; a registry material whose surface names the slug then gets these maps.

Poly Haven's terms (checked 2026-12-04): the assets are CC0; the API is free for any use, asks for
a unique User-Agent on every request, and for the person to see that the assets came from Poly
Haven ("Powered by Poly Haven"), which ``add`` prints and NOTICE.md carries. The User-Agent is
the generic name below: no person, project or address.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional

from lite_step.surfaces import lock as lockfile

API = "https://api.polyhaven.com"
USER_AGENT = "lite-step-textures/1.0"
CREDIT = "Powered by Poly Haven (https://polyhaven.com), CC0"
#: Our map kind -> the key of Poly Haven's ``/files`` record.
POLYHAVEN_MAPS = {"diff": "Diffuse", "nor_gl": "nor_gl", "arm": "arm", "disp": "Displacement"}
FORMATS = ("jpg", "png")
DEFAULT_MAPS = ("diff", "nor_gl", "arm")
DEFAULT_RESOLUTIONS = ("1k",)
#: Poly Haven's asset type of a texture (0 is an HDRI, 2 a model).
TEXTURE_TYPE = 1
_LIMIT = 256 * 1024 * 1024

Opener = Callable[[urllib.request.Request], object]


class TexturesError(Exception):
    pass


def _get(url: str, opener: Opener) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    try:
        with opener(request) as response:
            data = response.read(_LIMIT + 1)
    except urllib.error.HTTPError as exc:
        raise TexturesError(f"{url}: HTTP {exc.code}") from None
    except (urllib.error.URLError, OSError) as exc:
        raise TexturesError(f"{url}: {getattr(exc, 'reason', exc)}") from None
    if len(data) > _LIMIT:
        raise TexturesError(f"{url}: larger than {_LIMIT} bytes")
    return data


def _get_json(url: str, opener: Opener) -> dict:
    try:
        doc = json.loads(_get(url, opener))
    except ValueError as exc:
        raise TexturesError(f"{url}: not JSON ({exc})") from None
    if not isinstance(doc, dict):
        raise TexturesError(f"{url}: not a JSON object")
    return doc


def default_folder(cwd: Optional[Path] = None) -> Path:
    """``model/textures`` when run from a project's root, else ``textures`` here (the folder
    beside the model file, where the compile looks)."""
    cwd = cwd or Path.cwd()
    return cwd / "model" / "textures" if (cwd / "model").is_dir() else cwd / "textures"


def _size_from(info: dict, slug: str, size_mm: Optional[tuple[int, int]]) -> tuple[int, int]:
    stated = info.get("dimensions")
    if isinstance(stated, list) and len(stated) >= 2 and all(isinstance(v, (int, float)) and v > 0 for v in stated[:2]):
        real = (int(round(stated[0])), int(round(stated[1])))
    else:
        real = None
    if size_mm is not None:
        return size_mm
    if real is None:
        raise TexturesError(f"Poly Haven states no real size for {slug!r}; give it with --size-mm U,V (millimetres)")
    return real


def _pick(files: dict, slug: str, kind: str, resolution: str) -> tuple[str, dict]:
    by_resolution = files.get(POLYHAVEN_MAPS[kind])
    if not isinstance(by_resolution, dict):
        raise TexturesError(f"{slug!r} has no {kind} map on Poly Haven ({POLYHAVEN_MAPS[kind]})")
    by_format = by_resolution.get(resolution)
    if not isinstance(by_format, dict):
        have = ", ".join(sorted(k for k in by_resolution if isinstance(by_resolution[k], dict)))
        raise TexturesError(f"{slug!r} has no {kind} map at {resolution} (Poly Haven has {have})")
    for extension in FORMATS:
        record = by_format.get(extension)
        if isinstance(record, dict) and isinstance(record.get("url"), str) and isinstance(record.get("md5"), str):
            if not record["url"].startswith("https://"):
                raise TexturesError(f"{slug!r} {kind} {resolution}: the download is not https ({record['url']})")
            return extension, record
    raise TexturesError(f"{slug!r} has no {kind} map at {resolution} as jpg or png")


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(data)
    partial.replace(path)


def notice_text(doc: "lockfile.Lock") -> str:
    rows = []
    for slug, asset in sorted(doc.assets.items()):
        maps = ", ".join(f"{kind} {'/'.join(sorted(asset.files[kind]))}" for kind in lockfile.MAP_KINDS if kind in asset.files)
        authors = ", ".join(asset.authors or []) or "-"
        source = asset.url or asset.source
        rows.append(f"| `{slug}` | {source} | {authors} | {asset.licence} | {asset.size_mm[0]} x {asset.size_mm[1]} | {maps} | {asset.added} |")
    return ("# Textures\n\n"
            "The textures of this project, written by `lite-step textures add` and listed in `textures.lock.json`.\n"
            "Textures from Poly Haven are CC0 (public domain); they were fetched through the Poly Haven API.\n"
            f"{CREDIT}.\n\n"
            "| Texture | Source | Authors | Licence | One repeat (mm) | Maps | Added |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
            + "\n".join(rows) + "\n")


def add(slug: str, folder: Path, *, resolutions=DEFAULT_RESOLUTIONS, maps=DEFAULT_MAPS,
        size_mm: Optional[tuple[int, int]] = None, opener: Optional[Opener] = None,
        today: Optional[datetime.date] = None, log: Callable[[str], None] = print) -> dict:
    """Fetch one Poly Haven texture set into ``folder`` and record it in the lock. Returns the
    lock entry as written."""
    if not lockfile._SLUG.fullmatch(slug):
        raise TexturesError(f"{slug!r} is not a Poly Haven asset id ([a-z0-9_]+)")
    maps = tuple(dict.fromkeys(maps))
    if "diff" not in maps:
        raise TexturesError("--maps must include diff (the colour map)")
    for kind in maps:
        if kind not in POLYHAVEN_MAPS:
            raise TexturesError(f"unknown map {kind!r} (one of {', '.join(POLYHAVEN_MAPS)})")
    for resolution in resolutions:
        if resolution not in lockfile.RESOLUTIONS:
            raise TexturesError(f"unknown resolution {resolution!r} (one of {', '.join(lockfile.RESOLUTIONS)})")

    lock_path = folder / lockfile.FILE_NAME
    current = lockfile.load(lock_path) if lock_path.is_file() else lockfile.empty()
    opener = opener or urllib.request.urlopen

    info = _get_json(f"{API}/info/{slug}", opener)
    if info.get("type") != TEXTURE_TYPE:
        raise TexturesError(f"{slug!r} is not a texture on Poly Haven (type {info.get('type')!r})")
    size = _size_from(info, slug, size_mm)
    authors = [name for name in (info.get("authors") or {}) if isinstance(name, str) and name]
    if not authors:
        raise TexturesError(f"Poly Haven names no author for {slug!r}")
    files_doc = _get_json(f"{API}/files/{slug}", opener)

    # Every file is chosen and checked before any is written, so a refusal leaves the folder as it was.
    planned = []
    for kind in maps:
        for resolution in resolutions:
            extension, record = _pick(files_doc, slug, kind, resolution)
            planned.append((kind, resolution, extension, record))
    fetched = []
    for kind, resolution, extension, record in planned:
        relative = f"{slug}/{slug}_{kind}_{resolution}.{extension}"
        target = folder / relative
        data = target.read_bytes() if target.is_file() else None
        if data is None or hashlib.md5(data, usedforsecurity=False).hexdigest() != record["md5"]:
            data = _get(record["url"], opener)
        if hashlib.md5(data, usedforsecurity=False).hexdigest() != record["md5"]:
            raise TexturesError(f"{record['url']}: the file does not match the md5 Poly Haven states; nothing was written")
        if isinstance(record.get("size"), int) and record["size"] != len(data):
            raise TexturesError(f"{record['url']}: {len(data)} bytes, Poly Haven states {record['size']}; nothing was written")
        fetched.append((kind, resolution, relative, data))

    previous = current.assets.get(slug)
    files: dict = {}
    if previous is not None and previous.source == "polyhaven":
        files = {kind: {res: f.model_dump() for res, f in by_res.items()} for kind, by_res in previous.files.items()}
    for kind, resolution, relative, data in fetched:
        _write(folder / relative, data)
        files.setdefault(kind, {})[resolution] = {"path": relative, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    entry = {"source": "polyhaven", "sizeMm": list(size), "files": files, "licence": "CC0-1.0",
             "authors": authors, "url": f"https://polyhaven.com/a/{slug}",
             "added": (today or datetime.date.today()).isoformat()}
    assets = {name: asset.model_dump(mode="json", by_alias=True, exclude_none=True) for name, asset in current.assets.items()}
    assets[slug] = entry
    written = lockfile.loads(json.dumps({"textures": lockfile.VERSION, "assets": assets}))
    lockfile.dump(written, lock_path)
    (folder / lockfile.NOTICE_NAME).write_text(notice_text(written), encoding="utf-8", newline="\n")
    stated = info.get("dimensions")
    if size_mm is not None and isinstance(stated, list) and len(stated) >= 2:
        log(f"note: Poly Haven states {stated[0]:g} x {stated[1]:g} mm for {slug}; --size-mm {size[0]},{size[1]} is recorded")
    log(f"added {slug}: {', '.join(f'{k} {r}' for k, r, _, _ in fetched)}; one repeat {size[0]} x {size[1]} mm; "
        f"by {', '.join(authors)}, CC0")
    log(f"wrote {lock_path}")
    log(CREDIT)
    return entry


def check(folder: Path) -> list[str]:
    """Every file the lock lists is there and hashes as it says, and NOTICE.md names every texture.
    Returns the problems; empty when all is well."""
    lock_path = folder / lockfile.FILE_NAME
    if not lock_path.is_file():
        return [f"no {lock_path}"]
    try:
        doc = lockfile.load(lock_path)
    except lockfile.LockError as exc:
        return [f"{lock_path}: {exc}"]
    problems = []
    for slug, asset in sorted(doc.assets.items()):
        _found, missing = lockfile.asset_files(folder, slug, asset)
        problems.extend(f"{slug}: {why}" for why in missing)
    notice = folder / lockfile.NOTICE_NAME
    text = notice.read_text(encoding="utf-8") if notice.is_file() else ""
    problems.extend(f"{notice.name} does not name {slug}" for slug in sorted(doc.assets) if f"`{slug}`" not in text)
    return problems


def _pair(text: str) -> tuple[int, int]:
    try:
        u, v = (int(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not two whole millimetres, U,V") from None
    if u <= 0 or v <= 0:
        raise argparse.ArgumentTypeError(f"{text!r}: both sizes must be positive")
    return u, v


def _list(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in text.split(",") if part.strip())


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="lite-step textures", description="A project's own textures, from Poly Haven.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_add = sub.add_parser("add", help="fetch a Poly Haven texture set into the project's textures folder")
    p_add.add_argument("slug", help="the Poly Haven asset id, as in https://polyhaven.com/a/<id>")
    p_add.add_argument("--res", type=_list, default=DEFAULT_RESOLUTIONS, help="resolutions, comma-separated (default 1k)")
    p_add.add_argument("--maps", type=_list, default=DEFAULT_MAPS, help="maps, comma-separated (default diff,nor_gl,arm)")
    p_add.add_argument("--size-mm", type=_pair, default=None, help="real size of one repeat, U,V in mm, when Poly Haven states none")
    p_add.add_argument("--dir", type=Path, default=None, help="the textures folder (default model/textures, else ./textures)")
    p_check = sub.add_parser("check", help="every file present, every hash matching, NOTICE complete")
    p_check.add_argument("--dir", type=Path, default=None)
    args = parser.parse_args(argv)
    folder = (args.dir or default_folder()).resolve()
    try:
        if args.command == "add":
            add(args.slug, folder, resolutions=args.res, maps=args.maps, size_mm=args.size_mm)
            return 0
        problems = check(folder)
    except (TexturesError, lockfile.LockError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    if not problems:
        print(f"{folder / lockfile.FILE_NAME}: every file present and matching")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
