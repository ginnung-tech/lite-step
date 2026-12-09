"""``lite-step auth``: sign this computer in to Ginnung once, for the terminal, VS Code and Blender.

    lite-step auth login  [--api staging|production|URL] [--name NAME] [--no-browser] [--allow-file]
    lite-step auth status [--api …] [--json]
    lite-step auth logout [--api …]
    lite-step auth token  [--api …]          for programs: {"api", "token", "expiresAt"} on stdout
    lite-step auth ticket --audience DEVICE --nonce NONCE [--api …]
                                             for programs: {"api", "ticket", "expiresAt"} on stdout
    lite-step auth verify --ticket TICKET --nonce NONCE [--api …]
                                             for programs: {"api", "sameUser", "device" | "reason"} on stdout

``token`` is how the VS Code extension, ``git-credential-ginnung`` and the BCF MCP server get the token:
renewed when a day old, never logged. Exit 3: not signed in; exit 4: Ginnung refused it (this computer
is then signed out). ``refused`` (hidden) reads a token on stdin that Ginnung answered 401 to and forgets
it here when it is the signed-in one. ``login --json`` writes JSON lines (``code``, then ``signed-in``)
for a program that shows the code itself.

``ticket`` asks Ginnung for a local ticket (contract ``device-auth`` 0.2): a local program signed in to the
same account (Ginnung Datum, ``native-control`` 0.34) names its device id and a nonce in its hello, and
the ticket proves this computer's sign-in is that account. Same exit codes as ``token``.

``verify`` is the other side, for a program listening on this computer (Blender's and VS Code's bridge,
``local-bridge`` 2.0): it asks Ginnung whether a ticket a caller brought, for the nonce the listener handed
out, belongs to this computer's account and device. Same exit codes. ``status --json`` carries ``deviceId``,
the audience a caller names.

``login`` shows a code and opens WorkOS's page; approve it there. The tool then holds a Ginnung device
token for this computer in the OS keychain (contract ``device-auth``): 30 days, renewed while in use,
listed in Connected apps where it can be removed. ``lite-step project`` uses it. See ``store.py``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import webbrowser
from pathlib import Path


def _store():
    """store.py beside this file (tools are run by path, not imported as a package)."""
    name = "lite_step_tools_auth_store"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("store.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None, *, auth=None) -> int:
    store = _store()
    parser = argparse.ArgumentParser(prog="lite-step auth", description="Sign this computer in to Ginnung.")
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd, what in (("login", "sign in with your browser"), ("status", "who is signed in"), ("logout", "sign out"),
                      ("token", "print the token for a program (JSON)"),
                      ("ticket", "a local ticket for a program listening on this computer (JSON)"),
                      ("verify", "check a local ticket a program brought (JSON)"), ("refused", argparse.SUPPRESS)):
        p = sub.add_parser(cmd, help=what)
        p.add_argument("--api", help="staging, production or an https address (default: the last one signed in to)")
        if cmd == "login":
            p.add_argument("--name", help="this computer's name in Connected apps (default: the host name)")
            p.add_argument("--kind", default="cli", choices=store.KINDS, help=argparse.SUPPRESS)
            p.add_argument("--no-browser", action="store_true", help="print the link only")
            p.add_argument("--allow-file", action="store_true",
                           help="with no keyring (Linux without Secret Service): keep the token in ~/.ginnung/client-token.json")
        if cmd == "ticket":
            p.add_argument("--audience", required=True, help="the listening program's device id (its hello's auth.device)")
            p.add_argument("--nonce", required=True, help="the nonce its hello carried (auth.nonce)")
        if cmd == "verify":
            p.add_argument("--ticket", required=True, help="the ticket the caller brought")
            p.add_argument("--nonce", required=True, help="the nonce this listener put in its hello")
        if cmd in ("status", "login"):
            p.add_argument("--json", action="store_true", help="one JSON object on stdout")
    a = parser.parse_args(argv)
    try:
        auth = auth or store.Auth()
        api = auth.api(a.api)
        if a.command == "login" and a.json:
            def announce(link: str, code: str) -> None:
                print(json.dumps({"event": "code", "userCode": code, "verificationUri": link}), flush=True)
            s = auth.login(api, kind=a.kind, name=a.name, show=lambda m: None, announce=announce,
                           open_browser=None if a.no_browser else webbrowser.open, allow_file=a.allow_file)
            print(json.dumps({"event": "signed-in", "api": api, "email": s.email, "deviceName": s.device_name,
                              "expiresAt": s.expires_at, "store": s.store}), flush=True)
        elif a.command == "token":
            try:
                token = auth.token(api)
            except store.SignedOut as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 4
            if not token:
                print(f"error: not signed in to {api}: run `lite-step auth login`", file=sys.stderr)
                return 3
            s = auth.status(api)
            print(json.dumps({"api": api, "token": token, "expiresAt": s.expires_at if s else None}))
        elif a.command == "ticket":
            try:
                t = auth.ticket(api, a.audience, a.nonce)
            except store.SignedOut as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 4
            if t is None:
                print(f"error: not signed in to {api}: run `lite-step auth login`", file=sys.stderr)
                return 3
            print(json.dumps({"api": api, **t}))
        elif a.command == "verify":
            try:
                v = auth.verify(api, a.ticket, a.nonce)
            except store.SignedOut as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 4
            if v is None:
                print(f"error: not signed in to {api}: run `lite-step auth login`", file=sys.stderr)
                return 3
            print(json.dumps({"api": api, **v}))
        elif a.command == "refused":
            print(json.dumps({"forgotten": auth.refused(api, sys.stdin.read().strip())}))
        elif a.command == "login":
            s = auth.login(api, kind=a.kind, name=a.name, show=lambda m: print(m, file=sys.stderr),
                           open_browser=None if a.no_browser else webbrowser.open, allow_file=a.allow_file)
            print(f"Ginnung: {s.email} on {api}\nThis computer is \"{s.device_name}\" in Connected apps; "
                  f"the token is kept in {s.store} until {s.expires_at[:10]} and renewed while in use.")
        elif a.command == "status":
            s = auth.status(api)
            if a.json:
                print(json.dumps({"api": api, "signedIn": s is not None, "deviceId": auth.record.device_id(), **({"email": s.email, "deviceName": s.device_name,
                                  "expiresAt": s.expires_at, "store": s.store} if s else {})}))
            elif s is None:
                print(f"Not signed in to {api}. Run `lite-step auth login{'' if api == store.PRODUCTION_API else ' --api ' + api}`.")
            else:
                print(f"Ginnung: {s.email} on {api} (this computer: \"{s.device_name}\"; token until {s.expires_at[:10]})")
        else:
            was, problem = auth.logout(api)
            print(f"Signed out of {api}." if was else f"Not signed in to {api}.")
            if problem:
                print(f"warning: {problem}", file=sys.stderr)
    except store.AuthError as exc:
        if getattr(a, "json", False) and a.command == "login":
            print(json.dumps({"event": "error", "message": str(exc)}), flush=True)
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nSign-in cancelled.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
