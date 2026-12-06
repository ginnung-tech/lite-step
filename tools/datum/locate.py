"""Where this computer's Ginnung Datum is, and how to get one.

Three ways to have Datum, asked in this order by ``lite-step datum setup``:

1. **Installed** (the app's installer is coming): the usual install folders of this platform, and
   anything ``lite-step datum setup`` downloaded into ``~/.ginnung/datum/``.
2. **A local Datum source**: a clone of ``ginnung-tech/datum-source`` (``engine/project.godot``,
   ``tools/ginnung_native``, ``tools/ifc_bundle``) plus the Godot build its README names.
3. **A download** (coming): the headless renderer or the full app for this platform, from the
   releases of ``ginnung-tech/datum``.

Or **no Datum**: a choice like the others, kept so nothing asks again. Lite-STEP itself (compile,
tests, Lapin, Blender) works without it; what needs Datum (``WITHOUT_DATUM``) refuses and says so.

The choice is kept in ``~/.ginnung/datum.json`` (``$GINNUNG_CONFIG_DIR`` moves the folder), read strictly:
an unknown kind or a missing field is an error that names the file, never a guess.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Optional

SOURCE_REPO = "https://github.com/ginnung-tech/datum-source"
RELEASES_REPO = "ginnung-tech/datum"
RELEASES_PAGE = f"https://github.com/{RELEASES_REPO}/releases"
RELEASES_API = f"https://api.github.com/repos/{RELEASES_REPO}/releases/latest"
USER_AGENT = "lite-step-datum/1 (+https://ginnung.tech)"

Kind = Literal["source", "app", "headless", "none"]
KINDS: tuple[Kind, ...] = ("source", "app", "headless", "none")

# The workflows that do not work when the choice is no Datum.
WITHOUT_DATUM = (
    "`lite-step render` (the six views the vision validator looks at)",
    "the vision validator (agents/validation/vision) outside Gróa",
    "`lite-step datum open` and VS Code's Ginnung Native commands (a model, an evidence scene or a "
    "simulation result shown in Datum)",
)
Flavour = Literal["app", "headless"]
OS = Literal["windows", "macos", "linux"]

# A release asset names its platform with one of these words, split on - _ . and space.
_OS_WORDS: dict[OS, tuple[str, ...]] = {
    "windows": ("windows", "win64", "win"),
    "macos": ("macos", "mac", "darwin", "osx"),
    "linux": ("linux",),
}


class DatumError(Exception):
    """A Datum that cannot be used, said in words a person can act on."""


def home() -> Path:
    return Path(os.environ.get("GINNUNG_CONFIG_DIR") or Path.home() / ".ginnung")


def config_path() -> Path:
    return home() / "datum.json"


def downloads_dir() -> Path:
    return home() / "datum"


def this_os() -> OS:
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    if sys.platform.startswith("linux"):
        return "linux"
    raise DatumError(f"Datum has no build for this platform ({sys.platform})")


# ── the kept choice ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Datum:
    """The Datum Lite-STEP uses. ``godot`` is the Godot build a source runs on (``source`` only);
    ``none`` (no Datum, chosen) has neither a path nor a Godot build."""

    kind: Kind
    path: Optional[Path] = None
    godot: Optional[Path] = None

    def to_json(self) -> dict[str, str]:
        out = {"kind": self.kind}
        if self.path is not None:
            out["path"] = str(self.path)
        if self.godot is not None:
            out["godot"] = str(self.godot)
        return out


def read_config(path: Optional[Path] = None) -> Optional[Datum]:
    """The kept choice, or None when there is none. A file that is there but wrong raises."""
    path = path or config_path()
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise DatumError(f"{path}: not readable JSON ({e}); run `lite-step datum setup` again") from None
    if not isinstance(raw, dict):
        raise DatumError(f"{path}: expected an object, got {type(raw).__name__}")
    unknown = set(raw) - {"kind", "path", "godot"}
    if unknown:
        raise DatumError(f"{path}: unknown field(s) {sorted(unknown)}")
    return _datum_from(raw, path)


def _datum_from(raw: dict, path: Path) -> Datum:
    kind, where, godot = raw.get("kind"), raw.get("path"), raw.get("godot")
    if kind not in KINDS:
        raise DatumError(f"{path}: kind must be one of {list(KINDS)}, got {kind!r}")
    if kind == "none":
        if where is not None or godot is not None:
            raise DatumError(f"{path}: kind 'none' takes no path and no godot")
        return Datum(kind="none")
    if not isinstance(where, str) or not where:
        raise DatumError(f"{path}: path must be a non-empty string")
    if godot is None:
        return Datum(kind=kind, path=Path(where))
    if not isinstance(godot, str) or not godot or kind != "source":
        raise DatumError(f"{path}: godot is a non-empty string, and belongs to a source only (kind {kind!r})")
    return Datum(kind=kind, path=Path(where), godot=Path(godot))


def write_config(datum: Datum, path: Optional[Path] = None) -> Path:
    path = path or config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(datum.to_json(), indent=2) + "\n", encoding="utf-8")
    return path


# ── 1. installed ─────────────────────────────────────────────────────────────


def install_candidates(os_name: Optional[OS] = None) -> list[Path]:
    """Where an installed Datum would be on this platform. The installer is coming; these are the
    folders it is planned to use, and what ``lite-step datum setup`` downloads to."""
    os_name = os_name or this_os()
    out: list[Path] = []
    if os_name == "windows":
        for env in ("LOCALAPPDATA", "PROGRAMFILES"):
            base = os.environ.get(env)
            if base:
                out.append(Path(base) / ("Programs" if env == "LOCALAPPDATA" else "") / "Ginnung Datum")
    elif os_name == "macos":
        out += [Path("/Applications/Ginnung Datum.app"), Path.home() / "Applications" / "Ginnung Datum.app"]
    else:
        out += [Path.home() / ".local" / "share" / "ginnung-datum", Path("/opt/ginnung-datum")]
    on_path = shutil.which("ginnung-datum")
    if on_path:
        out.append(Path(on_path))
    return out


def find_installed(os_name: Optional[OS] = None) -> list[Datum]:
    """Every Datum found installed or downloaded, best first (a download names its kind)."""
    found: list[Datum] = []
    for flavour in ("headless", "app"):
        root = downloads_dir() / flavour
        if root.is_dir():
            for version in sorted((p for p in root.iterdir() if p.is_dir()), reverse=True):
                found.append(Datum(kind=flavour, path=version))
    for place in install_candidates(os_name):
        if place.exists():
            found.append(Datum(kind="app", path=place))
    return found


# ── 2. a local source ────────────────────────────────────────────────────────

SOURCE_MARKERS = ("engine/project.godot", "tools/ginnung_native/launch.py", "tools/ifc_bundle/bundle.py")


def source_problems(path: Path) -> list[str]:
    """What a folder lacks to be a Datum source; empty when it is one."""
    if not path.is_dir():
        return [f"{path} is not a folder"]
    return [f"no {m}" for m in SOURCE_MARKERS if not (path / m).is_file()]


_PROTOCOL_LINE = re.compile(r'^PROTOCOL\s*=\s*"(\d+)\.(\d+)"', re.MULTILINE)


def source_protocol(path: Path) -> Optional[tuple[int, int]]:
    """The native-control version a Datum source's client speaks (its ``PROTOCOL`` line), read without
    importing it; None when the line is not there."""
    try:
        text = (path / "tools" / "ginnung_native" / "client.py").read_text(encoding="utf-8")
    except OSError:
        return None
    m = _PROTOCOL_LINE.search(text)
    return (int(m.group(1)), int(m.group(2))) if m else None


def source_imported(path: Path) -> bool:
    """Whether Godot has imported the source's engine (``engine/.godot/imported``)."""
    return (path / "engine" / ".godot" / "imported").is_dir()


def source_guesses(start: Path) -> list[Path]:
    """Datum sources that sit beside this Lite-STEP checkout (or one level up), as people clone them."""
    names = ("datum-source", "datum", "ginnung-native")
    seen: list[Path] = []
    for base in (start.parent, start.parent.parent):
        for name in names:
            p = (base / name).resolve()
            if p not in seen and not source_problems(p):
                seen.append(p)
    return seen


def godot_guess() -> Optional[Path]:
    """$GODOT_BIN when it names a file."""
    env = os.environ.get("GODOT_BIN")
    return Path(env) if env and Path(env).is_file() else None


# ── 3. a download ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Asset:
    name: str
    url: str
    size: int
    sha256: Optional[str]


@dataclass(frozen=True)
class Release:
    tag: str
    assets: tuple[Asset, ...]


Fetch = Callable[[str], bytes]


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def latest_release(fetch: Fetch = _fetch) -> Optional[Release]:
    """The newest published release, or None when there is none yet. A network failure raises."""
    try:
        raw = json.loads(fetch(RELEASES_API))
    except urllib.error.HTTPError as e:
        if e.code == 404:  # GitHub's answer for a repository with no release
            return None
        raise DatumError(f"asking {RELEASES_PAGE} for its latest release failed: HTTP {e.code}") from None
    except urllib.error.URLError as e:
        raise DatumError(f"could not reach {RELEASES_PAGE}: {e.reason}") from None
    if not isinstance(raw, dict) or not isinstance(raw.get("tag_name"), str):
        raise DatumError(f"{RELEASES_API} answered without a tag_name")
    assets = []
    for a in raw.get("assets") or []:
        digest = a.get("digest") or ""
        assets.append(Asset(name=str(a["name"]), url=str(a["browser_download_url"]), size=int(a.get("size") or 0),
                            sha256=digest[7:] if digest.startswith("sha256:") else None))
    return Release(tag=raw["tag_name"], assets=tuple(assets))


def pick_asset(release: Release, flavour: Flavour, os_name: Optional[OS] = None) -> Optional[Asset]:
    """The release's file for this platform and flavour: its name holds a platform word, and
    ``headless`` exactly when the headless renderer is wanted."""
    os_name = os_name or this_os()
    machine = platform.machine().lower()
    best: Optional[Asset] = None
    for a in release.assets:
        words = set(re.split(r"[-_.\s]+", a.name.lower()))
        if not words & set(_OS_WORDS[os_name]):
            continue
        if ("headless" in words) != (flavour == "headless"):
            continue
        if not a.name.lower().endswith((".zip", ".tar.gz", ".tgz", ".dmg", ".exe", ".msi", ".appimage")):
            continue
        # Prefer the file for this machine's CPU when the release has several.
        if best is None or machine in words:
            best = a
    return best


def download(asset: Asset, release: Release, flavour: Flavour, fetch: Fetch = _fetch) -> Datum:
    """Fetch the asset into ``~/.ginnung/datum/<flavour>/<tag>/`` (checked by its sha256 when the
    release gives one) and unpack an archive there."""
    dest = downloads_dir() / flavour / release.tag
    dest.mkdir(parents=True, exist_ok=True)
    data = fetch(asset.url)
    if asset.sha256 and hashlib.sha256(data).hexdigest() != asset.sha256:
        raise DatumError(f"{asset.name}: sha256 does not match the release's; nothing was kept")
    target = dest / asset.name
    target.write_bytes(data)
    name = asset.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(target) as z:
            z.extractall(dest)
        target.unlink()
    elif name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(target) as t:
            t.extractall(dest, filter="data")
        target.unlink()
    return Datum(kind=flavour, path=dest)
