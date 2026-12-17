"""``lite-step project``: a Ginnung project as a Git clone, from any terminal.

    lite-step project clone P0001 [folder]     the project's repository, cloned
    lite-step project push [folder] [-m "…"]   commit what changed and push it to Ginnung
    lite-step project pull [folder]            fetch and fast-forward
    lite-step project migrate [folder]         move a clone from model/ to project/ (staged, no commit)

It speaks Ginnung's API, not a socket on this machine: a short-lived Git token is asked for per
command (``POST /git/tokens``, contract ``git-workspace``) with the person's client token: from
``GINNUNG_CLIENT_TOKEN`` (CI, containers), else this computer's sign-in (``lite-step auth login``, the
OS keychain, renewed while in use), else ``~/.ginnung/client-token.json`` (``{"token", "apiBaseUrl"}``). The Git token is handed to Git through a credential helper in the
environment of that one command: it is never written to the clone's config, never part of a URL and
never on a command line.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_API = "https://api.ginnung.tech"
PROJECT_RE = re.compile(r"^(?:default|P(?:000[1-9]|00[1-9]\d|0[1-9]\d{2}|[1-9]\d{3,5}))$")
REMOTE = "ginnung"
USER_AGENT = "lite-step-project/1 (+https://ginnung.tech)"
SECRET_ENV = "GINNUNG_GIT_SECRET"
#: A new repository's ``.gitattributes``: Git never rewrites the line endings under ``project/`` (contract
#: ginnung-folder), so the model's files keep their bytes and their hashes on every computer.
ATTRIBUTES = "project/** -text"


# ginnung.json, as contract repo-files 1.12 ``ginnung.schema.json`` states it (from git-workspace's ``ginnungManifest``).
# Checked here by hand, as ``survey layer|scene`` check theirs: the schema would only add a jsonschema dependency.
# The contract's fixtures are vendored in lite_step/tests/fixtures/repo-files/ginnung and must be refused at their paths.
_DESCRIPTOR_KEYS = {"schemaVersion", "projectId", "name", "ifcSchema", "bcf", "files", "git", "resolver", "upstream", "repository", "integrations"}
_DESCRIPTOR_ID = re.compile(r"^P[0-9]{4,6}$")
_IFC_SCHEMAS = ("IFC4X3_ADD2", "IFC4X3", "IFC4", "IFC2X3")
_BCF_URL = re.compile(r"^(?:https://[^?#@]+|http://(?:127\.0\.0\.1|localhost|\[::1\])(?::[0-9]{1,5})?(?:/[^?#@]*)?)/bcf/2\.1$")
_FILES_ORIGIN = re.compile(r"^https://[^/?#@]+$")
_SHA1 = re.compile(r"^[0-9a-f]{40}$")
_TAG = re.compile(r"^v[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9.]+)?$")
_SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
_SEMVER = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
_BRANCH = re.compile(r"^(?!.*\.\.)(?!.*//)(?:[A-Za-z0-9]|[A-Za-z0-9][A-Za-z0-9._/-]{0,198}[A-Za-z0-9_-])$")
_INTEGRATION_KINDS = ("thatopen",)


def _str(v: object) -> bool:
    return isinstance(v, str)


def _object(v: object, path: str, required: tuple, allowed: set, out: list) -> bool:
    """``v`` is an object with ``required`` keys and no keys outside ``allowed``; problems go to ``out``."""
    if not isinstance(v, dict):
        out.append((path or "(root)", "must be an object"))
        return False
    for k in sorted(set(v) - allowed):
        out.append((f"{path}.{k}" if path else k, "is not a key this file takes"))
    for k in required:
        if k not in v:
            out.append((f"{path}.{k}" if path else k, "is required"))
    return True


def descriptor_problems(doc: object) -> list[tuple[str, str]]:
    """Every way ``doc`` breaks the ``ginnung.json`` schema, as ``(path, reason)``; empty when it is one."""
    out: list[tuple[str, str]] = []
    if not _object(doc, "", ("schemaVersion", "projectId"), _DESCRIPTOR_KEYS, out):
        return out
    if "schemaVersion" in doc and (doc["schemaVersion"] != 1 or isinstance(doc["schemaVersion"], bool)):
        out.append(("schemaVersion", "must be 1"))
    if "projectId" in doc and not (_str(doc["projectId"]) and _DESCRIPTOR_ID.fullmatch(doc["projectId"])):
        out.append(("projectId", "must be P and 4 to 6 digits"))
    if "name" in doc and not (_str(doc["name"]) and len(doc["name"]) <= 200):
        out.append(("name", "must be text of at most 200 characters"))
    if "ifcSchema" in doc and doc["ifcSchema"] not in _IFC_SCHEMAS:
        out.append(("ifcSchema", f"must be one of {', '.join(_IFC_SCHEMAS)}"))
    if "resolver" in doc and doc["resolver"] not in ("ginnung", "local"):
        out.append(("resolver", "must be ginnung or local"))
    bcf = doc.get("bcf")
    if "bcf" in doc and _object(bcf, "bcf", ("baseUrl", "projectId"), {"baseUrl", "projectId"}, out):
        if "baseUrl" in bcf and not (_str(bcf["baseUrl"]) and _BCF_URL.fullmatch(bcf["baseUrl"])):
            out.append(("bcf.baseUrl", "must be an https URL, or http on loopback, ending in /bcf/2.1"))
        if "projectId" in bcf and not (_str(bcf["projectId"]) and bcf["projectId"]):
            out.append(("bcf.projectId", "must be non-empty text"))
    files = doc.get("files")
    if "files" in doc and _object(files, "files", ("origin",), {"origin"}, out):
        if "origin" in files and not (_str(files["origin"]) and _FILES_ORIGIN.fullmatch(files["origin"])):
            out.append(("files.origin", "must be https://<host>, with no path"))
    git = doc.get("git")
    if "git" in doc and _object(git, "git", (), {"hub", "upstreams"}, out):
        if "hub" in git and not _str(git["hub"]):
            out.append(("git.hub", "must be text"))
        if "upstreams" in git:
            if not isinstance(git["upstreams"], list):
                out.append(("git.upstreams", "must be a list"))
            else:
                for i, u in enumerate(git["upstreams"]):
                    p = f"git.upstreams[{i}]"
                    if _object(u, p, ("name", "url"), {"name", "url"}, out):
                        out.extend((f"{p}.{k}", "must be text") for k in ("name", "url") if k in u and not _str(u[k]))
    up = doc.get("upstream")
    if "upstream" in doc and _object(up, "upstream", ("tag", "commit", "litestepRuntimeVersion", "litestepMetaVersion"),
                                     {"tag", "commit", "litestepRuntimeVersion", "litestepMetaVersion"}, out):
        if "tag" in up and not (_str(up["tag"]) and len(up["tag"]) <= 64 and _TAG.fullmatch(up["tag"])):
            out.append(("upstream.tag", "must be a release tag such as v1.2.3"))
        if "commit" in up and not (_str(up["commit"]) and _SHA1.fullmatch(up["commit"])):
            out.append(("upstream.commit", "must be a 40-character commit hash"))
        rv = up.get("litestepRuntimeVersion")
        if "litestepRuntimeVersion" in up and not (_str(rv) and 1 <= len(rv) <= 32):
            out.append(("upstream.litestepRuntimeVersion", "must be text of 1 to 32 characters"))
        mv = up.get("litestepMetaVersion")
        if "litestepMetaVersion" in up and not (isinstance(mv, int) and not isinstance(mv, bool) and mv >= 1):
            out.append(("upstream.litestepMetaVersion", "must be a whole number of at least 1"))
    # repo-files 1.12 (git-workspace, P16): the repository skill and the connected document systems. No secrets.
    rep = doc.get("repository")
    if "repository" in doc and _object(rep, "repository", ("skill", "version"), {"skill", "version"}, out):
        if "skill" in rep and not (_str(rep["skill"]) and _SLUG.fullmatch(rep["skill"])):
            out.append(("repository.skill", "must be a lower-case id such as ginnung-aec"))
        if "version" in rep and not (_str(rep["version"]) and _SEMVER.fullmatch(rep["version"])):
            out.append(("repository.version", "must be a version such as 1.0.0"))
    if "integrations" in doc:
        ints = doc["integrations"]
        if not isinstance(ints, list) or len(ints) > 8:
            out.append(("integrations", "must be a list of at most 8"))
        else:
            for i, it in enumerate(ints):
                p = f"integrations[{i}]"
                if _object(it, p, ("id", "kind", "branch"), {"id", "kind", "branch"}, out):
                    if "id" in it and not (_str(it["id"]) and _SLUG.fullmatch(it["id"])):
                        out.append((f"{p}.id", "must be a lower-case id"))
                    if "kind" in it and it["kind"] not in _INTEGRATION_KINDS:
                        out.append((f"{p}.kind", f"must be one of {', '.join(_INTEGRATION_KINDS)}"))
                    if "branch" in it and not (_str(it["branch"]) and _BRANCH.fullmatch(it["branch"])):
                        out.append((f"{p}.branch", "must be a branch name"))
    return out


class ProjectError(Exception):
    def __init__(self, message: str, *, refused: bool = False):
        super().__init__(message)
        self.refused = refused        # Ginnung answered 401: the client token itself was refused


def _auth_store():
    """tools/auth/store.py (tools are run by path, not imported as a package)."""
    import importlib.util
    name = "lite_step_tools_auth_store"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent.parent / "auth" / "store.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _forget_refused(token: str, api: str, *, auth=None) -> bool:
    """After a 401: drop the signed-in token if it was the one refused (never an env or file token)."""
    store = _auth_store()
    try:
        return (auth or store.Auth()).refused(api, token)
    except store.AuthError as exc:
        print(f"lite-step: could not forget the refused sign-in ({exc})", file=sys.stderr)
        return False


def client_token(home: Path | None = None, api: str | None = None, *, auth=None) -> tuple[str, str]:
    """The person's client token and the API it is for."""
    env = os.environ.get("GINNUNG_CLIENT_TOKEN", "").strip()
    api = (api or os.environ.get("GINNUNG_API_BASE_URL", "")).strip()
    if not env:
        store = _auth_store()
        try:
            auth = auth or store.Auth(home=home)
            signed_api = auth.api(api or None)
            signed = auth.token(signed_api)
        except store.AuthError as exc:
            raise ProjectError(str(exc)) from exc
        if signed:
            return signed, signed_api
        if api:
            api = signed_api                      # `staging` / `production` mean the same here
    path = (home or Path.home()) / ".ginnung" / "client-token.json"
    stored: dict = {}
    if path.is_file():
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ProjectError(f"{path} is not JSON ({exc})") from exc
    token = env or str(stored.get("token") or "")
    if not token:
        raise ProjectError("not signed in: run `lite-step auth login` (or set GINNUNG_CLIENT_TOKEN)")
    return token, (api or str(stored.get("apiBaseUrl") or DEFAULT_API)).rstrip("/")


def git_token(project: str, scope: str, *, token: str, api: str, opener=urllib.request.urlopen) -> dict:
    """A short-lived Git token for a project: ``{remote, repoName, scope, token, expiresAt}``."""
    if not PROJECT_RE.fullmatch(project):
        raise ProjectError(f"'{project}' is not a project id (P0001 …)")
    if not api.startswith("https://") and not re.match(r"^http://(localhost|127\.0\.0\.1)(:\d+)?$", api):
        raise ProjectError(f"the API must be https (got {api})")
    request = urllib.request.Request(
        f"{api}/git/tokens", method="POST",
        data=json.dumps({"target": "project", "projectId": project, "scope": scope}).encode("utf-8"),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json", "User-Agent": USER_AGENT})
    try:
        with opener(request, timeout=30) as reply:
            doc = json.loads(reply.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        why = {401: "the client token was refused: sign in again", 403: f"this account may not {scope} {project}",
               404: f"no project {project}"}.get(exc.code, f"HTTP {exc.code}")
        raise ProjectError(f"Ginnung gave no Git token: {why}", refused=exc.code == 401) from exc
    except (OSError, ValueError) as exc:     # URLError is an OSError: unreachable, refused, timed out
        raise ProjectError(f"Ginnung could not be reached at {api} ({exc})") from exc
    for key in ("remote", "token", "scope"):
        if not isinstance(doc.get(key), str) or not doc[key]:
            raise ProjectError(f"the Git token reply has no '{key}'")
    # A loopback API (a test, a local stack) may name a remote on this machine; Ginnung names https only.
    local = api.startswith("http://")
    if re.search(r"[\s@]", doc["remote"]) or not (doc["remote"].startswith("https://") or local):
        raise ProjectError("the Git token reply names a remote that is not a plain https address")
    return doc


def _git(args: list[str], *, cwd: Path | None = None, secret: str | None = None) -> subprocess.CompletedProcess:
    """Runs git. With ``secret``, Git is given it through a credential helper that reads the
    environment of this one process: the secret is in no argument and in no file."""
    env = dict(os.environ)
    cmd = ["git"]
    if secret is not None:
        if re.search(r"[\r\n\0]", secret):
            raise ProjectError("the Git token holds a control character")
        env[SECRET_ENV] = secret.split("?")[0]
        env["GIT_TERMINAL_PROMPT"] = "0"
        cmd += ["-c", "credential.helper=", "-c", f"credential.helper=!f() {{ echo username=x; echo \"password=${SECRET_ENV}\"; }}; f"]
    done = subprocess.run(cmd + args, cwd=str(cwd) if cwd else None, env=env, capture_output=True, text=True)
    return done


def _must(done: subprocess.CompletedProcess, what: str) -> str:
    if done.returncode != 0:
        raise ProjectError(f"{what} failed: {(done.stderr or done.stdout).strip().splitlines()[-1] if (done.stderr or done.stdout).strip() else 'git exited ' + str(done.returncode)}")
    return done.stdout


def project_of(folder: Path) -> str:
    """The project a clone belongs to, from its ``ginnung.json``."""
    descriptor = folder / "ginnung.json"
    if not descriptor.is_file():
        raise ProjectError(f"{folder} holds no ginnung.json: it is not a Ginnung project (clone one with `lite-step project clone`)")
    try:
        project = json.loads(descriptor.read_text(encoding="utf-8")).get("projectId")
    except ValueError as exc:
        raise ProjectError(f"{descriptor} is not JSON ({exc})") from exc
    if not isinstance(project, str) or not PROJECT_RE.fullmatch(project):
        raise ProjectError(f"{descriptor} names no project id")
    return project


def clone(project: str, folder: Path, *, token: str, api: str, opener=urllib.request.urlopen) -> dict:
    if folder.exists() and any(folder.iterdir()):
        raise ProjectError(f"{folder} is not empty")
    grant = git_token(project, "read", token=token, api=api, opener=opener)
    _must(_git(["clone", "--quiet", "--origin", REMOTE, grant["remote"], str(folder)], secret=grant["token"]), "the clone")
    head = _git(["rev-parse", "--verify", "--quiet", "HEAD"], cwd=folder)
    empty = head.returncode != 0
    return {"project": project, "folder": str(folder), "commit": head.stdout.strip() or None, "empty": empty,
            "descriptor": _descriptor(folder, project, grant.get("project")), "attributes": _attributes(folder, empty)}


def _attributes(folder: Path, empty: bool) -> str:
    """Sees to the ``.gitattributes`` line of a new repository: ``written`` when the project is empty (this clone
    starts its history, so the first push commits the line), ``present`` when the repository carries the line,
    ``absent`` when a repository with history does not: its committed files are not changed here
    (``lite-step project migrate`` adds the line to a layout-1 clone)."""
    path = folder / ".gitattributes"
    if path.is_symlink() or (os.path.lexists(path) and not path.is_file()):
        raise ProjectError(f"{path} in the repository is not a plain file: nothing was written")
    text = path.read_text(encoding="utf-8") if path.is_file() else None
    if text is not None and ATTRIBUTES in text.splitlines():
        return "present"
    if not empty:
        return "absent"
    out = (text or "") + ("" if not text or text.endswith("\n") else "\n") + ATTRIBUTES + "\n"
    path.write_bytes(out.encode("utf-8"))
    return "written"


def _descriptor(folder: Path, project: str, given: object) -> str:
    """Sees to the clone's ``ginnung.json``: ``present`` when the repository carries one, ``written`` when it had
    none and Ginnung's token reply named the project's (a project cloned before its first build: nothing has
    run yet that could commit one), ``missing`` when neither. Ginnung is the file's author; it is written as
    given and never made up here. The next push commits it."""
    path = folder / "ginnung.json"
    if path.is_symlink() or (os.path.lexists(path) and not path.is_file()):
        # A link (even one that points nowhere) or a folder under that name came from the repository: writing
        # "through" it could put the file outside the clone.
        raise ProjectError(f"{path} in the repository is not a plain file: nothing was written")
    if path.is_file():
        return "present"
    if given is None:
        return "missing"
    if not isinstance(given, dict) or given.get("schemaVersion") != 1 or given.get("projectId") != project:
        raise ProjectError(f"Ginnung's reply describes another project than {project}, or in a form this version "
                           "does not read: nothing was written (update lite-step, or report it)")
    problems = descriptor_problems(given)
    if problems:
        said = "; ".join(f"{path} {why}" for path, why in problems[:10])
        raise ProjectError(f"the ginnung.json in Ginnung's reply breaks its schema (contract repo-files, "
                           f"ginnung.schema.json): {said}. Nothing was written (update lite-step, or report it)")
    path.write_bytes((json.dumps(given, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return "written"


def push(folder: Path, message: str | None, *, token: str, api: str, opener=urllib.request.urlopen) -> dict:
    project = project_of(folder)
    _must(_git(["add", "--all"], cwd=folder), "staging the changes")
    committed = False
    if _git(["diff", "--cached", "--quiet"], cwd=folder).returncode != 0:
        _must(_git(["commit", "--quiet", "-m", message or "Update the model"], cwd=folder), "the commit")
        committed = True
    if _git(["rev-parse", "--verify", "--quiet", "HEAD"], cwd=folder).returncode != 0:
        raise ProjectError("there is nothing to push: the clone has no commit and no changes")
    grant = git_token(project, "write", token=token, api=api, opener=opener)
    _must(_git(["push", "--quiet", grant["remote"], "HEAD:refs/heads/main"], cwd=folder, secret=grant["token"]), "the push")
    return {"project": project, "commit": _must(_git(["rev-parse", "HEAD"], cwd=folder), "reading HEAD").strip(), "committed": committed}


def pull(folder: Path, *, token: str, api: str, opener=urllib.request.urlopen) -> dict:
    project = project_of(folder)
    grant = git_token(project, "read", token=token, api=api, opener=opener)
    _must(_git(["pull", "--quiet", "--ff-only", grant["remote"], "main"], cwd=folder, secret=grant["token"]), "the pull")
    return {"project": project, "commit": _must(_git(["rev-parse", "HEAD"], cwd=folder), "reading HEAD").strip()}


def _migrate(folder: Path, *, as_json: bool) -> int:
    """No token: the move is local. Staged, not committed: the person reviews it and pushes."""
    import importlib.util  # by path: importing the lite_step package costs a second of imports
    spec = importlib.util.spec_from_file_location(
        "_project_layout", Path(__file__).resolve().parents[2] / "lite_step" / "project_layout.py")
    layout = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(layout)
    LayoutError, migrate = layout.LayoutError, layout.migrate
    try:
        out = migrate(folder)
    except LayoutError as exc:
        print(json.dumps({"error": str(exc)}) if as_json else f"error: {exc}", file=sys.stdout if as_json else sys.stderr)
        return 1
    if as_json:
        print(json.dumps(out, ensure_ascii=False))
    else:
        models = ", ".join(i["id"] for i in out["scene"]["items"])
        print(f"moved {out['moved']} file(s) from model/ to project/ (models: {models})"
              + (f"; {len(out['untracked'])} untracked file(s) moved too" if out["untracked"] else "")
              + "\nwrote project/scene.json and .gitattributes; review with `git status`, then `lite-step project push`")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lite-step project", description="A Ginnung project as a Git clone.")
    parser.add_argument("--json", action="store_true", help="one JSON object on stdout")
    parser.add_argument("--api", help="Ginnung's API (default: from the client token file, else production)")
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("clone", help="clone a project's repository")
    c.add_argument("project")
    c.add_argument("folder", nargs="?")
    p = sub.add_parser("push", help="commit what changed and push it to Ginnung")
    p.add_argument("folder", nargs="?", default=".")
    p.add_argument("-m", "--message")
    u = sub.add_parser("pull", help="fetch and fast-forward")
    u.add_argument("folder", nargs="?", default=".")
    m = sub.add_parser("migrate", help="move the clone from model/ to project/ (contract git-workspace layout 2)")
    m.add_argument("folder", nargs="?", default=".")
    a = parser.parse_args(argv)
    if a.command == "migrate":
        return _migrate(Path(a.folder).resolve(), as_json=a.json)
    try:
        token, api = client_token(api=a.api)
        api = api.rstrip("/")
        if a.command == "clone":
            out = clone(a.project, Path(a.folder or a.project).resolve(), token=token, api=api)
            said = f"cloned {out['project']} into {out['folder']}" + (" (the project is empty)" if out["empty"] else f" at {out['commit'][:7]}")
            if out["attributes"] == "written":
                said += "\nwrote .gitattributes (project/** -text: Git keeps the model's bytes); your next push commits it"
            if out["descriptor"] == "written":
                said += "\nwrote ginnung.json (the project had none yet); your next push commits it"
            elif out["descriptor"] == "missing":
                said += ("\nthe project has no ginnung.json yet and Ginnung named none: `lite-step project push` "
                         "will refuse this clone until the project has been built once in the app")
        elif a.command == "push":
            out = push(Path(a.folder).resolve(), a.message, token=token, api=api)
            said = f"pushed {out['commit'][:7]} to {out['project']}" + ("" if out["committed"] else " (nothing new to commit)")
        else:
            out = pull(Path(a.folder).resolve(), token=token, api=api)
            said = f"{out['project']} is at {out['commit'][:7]}"
    except ProjectError as exc:
        if exc.refused and _forget_refused(token, api):
            exc = ProjectError("Ginnung refused this computer's sign-in (revoked in Connected apps, or expired), "
                               "so it is forgotten here: run `lite-step auth login`")
        print(json.dumps({"error": str(exc)}) if a.json else f"error: {exc}", file=sys.stdout if a.json else sys.stderr)
        return 1
    print(json.dumps(out) if a.json else said)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
