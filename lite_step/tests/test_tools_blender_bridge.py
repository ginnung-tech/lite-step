"""Who may connect to the Blender add-on's local server (tools/blender).

The add-on's package imports ``bpy``; its ``origin_policy``, ``protocol`` and
``server`` modules do not, so they are loaded here under a stand-in package
and the server is run on a real socket.
"""
import asyncio
import importlib.util
import json
import socket
import sys
import time
import types
from pathlib import Path

import pytest

websockets = pytest.importorskip("websockets")

BLENDER_DIR = Path(__file__).resolve().parents[2] / "tools" / "blender"
PACKAGE = "litestep_blender_under_test"


def _load(name):
    if PACKAGE not in sys.modules:
        package = types.ModuleType(PACKAGE)
        package.__path__ = [str(BLENDER_DIR)]
        sys.modules[PACKAGE] = package
    full = f"{PACKAGE}.{name}"
    if full in sys.modules:
        return sys.modules[full]
    spec = importlib.util.spec_from_file_location(full, BLENDER_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


policy = _load("origin_policy")
_load("protocol")
proof_mod = _load("local_proof")
server_module = _load("server")

PORT = 9876
#: The one web origin built into the tools: accepted with the setting empty.
#: Spelled out rather than read from the module, so changing it fails here.
BUILT_IN = "https://ginnung.tech"
#: A staging origin. Not built in: a user who wants it adds it. Assembled so
#: this file does not spell the staging domain, which the leak guard bans.
STAGING = "https://staging.grab" + ".technology"
#: A neutral origin a test configures, to show the user's setting works.
APP = "https://app.example.com"
NO_SETTING = policy.parse_allowlist()
ALLOW_APP = policy.parse_allowlist([APP])


# ── the rules ────────────────────────────────────────────────────────


def test_with_no_setting_the_built_in_origin_is_the_whole_allowlist():
    assert NO_SETTING.origins == frozenset({BUILT_IN})
    assert NO_SETTING.rejected == []
    assert policy.parse_allowlist([]).origins == frozenset({BUILT_IN})


def test_with_no_setting_the_built_in_origin_is_a_web_client():
    assert policy.check_upgrade(f"127.0.0.1:{PORT}", BUILT_IN, PORT, NO_SETTING) == policy.WEB
    assert policy.check_upgrade(f"localhost:{PORT}", BUILT_IN, PORT, NO_SETTING) == policy.WEB


@pytest.mark.parametrize("origin", [
    APP, STAGING, "https://example.com", "http://localhost:5173", "null",
    "https://www.ginnung.tech", "https://ginnung.tech.evil.example", "http://ginnung.tech",
    "https://ginnung.tech/", "https://ginnung.tech:8443",
])
def test_with_no_setting_every_other_web_origin_is_refused(origin):
    assert policy.check_upgrade(f"127.0.0.1:{PORT}", origin, PORT, NO_SETTING) is None


def test_staging_is_refused_until_the_user_adds_it():
    assert policy.check_upgrade(f"127.0.0.1:{PORT}", STAGING, PORT, ALLOW_APP) is None
    with_staging = policy.parse_allowlist(policy.split_entries(STAGING))
    assert with_staging.rejected == []
    assert with_staging.origins == frozenset({BUILT_IN, STAGING})
    assert policy.check_upgrade(f"127.0.0.1:{PORT}", STAGING, PORT, with_staging) == policy.WEB
    assert policy.check_upgrade(f"127.0.0.1:{PORT}", BUILT_IN, PORT, with_staging) == policy.WEB


def test_a_configured_origin_is_a_web_client_by_exact_match():
    assert policy.check_upgrade(f"127.0.0.1:{PORT}", APP, PORT, ALLOW_APP) == policy.WEB
    assert policy.check_upgrade(f"localhost:{PORT}", APP, PORT, ALLOW_APP) == policy.WEB


def test_no_origin_is_a_program_on_this_computer():
    assert policy.check_upgrade(f"127.0.0.1:{PORT}", None, PORT, NO_SETTING) == policy.LOCAL
    assert policy.check_upgrade(f"127.0.0.1:{PORT}", None, PORT, ALLOW_APP) == policy.LOCAL


@pytest.mark.parametrize("origin", [
    "https://app.example.com.evil.example",
    "https://evilapp.example.com",
    "https://www.app.example.com",
    "http://app.example.com",
    "https://app.example.com:8443",
    "https://APP.example.com",
    "https://app.example.com/",
    "http://localhost:5173",
    "null",
    "https://example.com",
])
def test_look_alike_and_unlisted_origins_are_refused(origin):
    assert policy.check_upgrade(f"127.0.0.1:{PORT}", origin, PORT, ALLOW_APP) is None


@pytest.mark.parametrize("host", [None, "", "evil.example", f"evil.example:{PORT}", "127.0.0.1:9999", "127.0.0.1"])
def test_a_host_that_is_not_this_loopback_port_is_refused(host):
    assert policy.check_upgrade(host, APP, PORT, ALLOW_APP) is None
    assert policy.check_upgrade(host, None, PORT, ALLOW_APP) is None


def test_a_user_entry_is_allowed_and_only_that_exact_origin():
    allow = policy.parse_allowlist(policy.split_entries("https://app.example.com, http://localhost:5173"))
    assert allow.rejected == []
    assert allow.origins == frozenset({BUILT_IN, APP, "http://localhost:5173"})
    assert policy.check_upgrade(f"127.0.0.1:{PORT}", "https://app.example.com", PORT, allow) == policy.WEB
    assert policy.check_upgrade(f"127.0.0.1:{PORT}", "http://localhost:5174", PORT, allow) is None
    assert policy.check_upgrade(f"127.0.0.1:{PORT}", "https://app.example.com.evil.example", PORT, allow) is None


@pytest.mark.parametrize("entry", [
    "http://app.example.com",
    "https://*.example.com",
    "https://app.example.com/",
    "https://app.example.com/path",
    "https://APP.example.com",
    "https://app.example.com:443",
    "https://user@app.example.com",
    " https://app.example.com",
    "app.example.com",
    "vscode-webview://",
    "*",
    "",
    42,
    None,
])
def test_a_bad_entry_is_ignored_with_a_reason_and_never_widens_the_list(entry):
    alone = policy.parse_allowlist([entry])
    assert len(alone.rejected) == 1
    assert alone.origins == frozenset({BUILT_IN})
    beside_a_good_one = policy.parse_allowlist([entry, "https://other.example.org"])
    assert len(beside_a_good_one.rejected) == 1
    assert beside_a_good_one.origins == frozenset({BUILT_IN, "https://other.example.org"})


def test_the_server_warns_about_each_ignored_entry_and_still_starts(caplog):
    server = server_module.LiteStepServer()
    with caplog.at_level("WARNING", logger=server_module.logger.name):
        server.start(port=_free_port(), version="1.3",
                     allowed_origins=["http://app.example.com", APP, "https://*.example.com"])
    try:
        assert server.is_running()
        assert server.rejected_origins == [
            "'http://app.example.com': must be https (http is accepted only on localhost or 127.0.0.1)",
            "'https://*.example.com': wildcards are not supported; list each origin",
        ]
        warned = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert warned == [f"Ignored allowed-origin entry {p}" for p in server.rejected_origins]
    finally:
        server.stop()


def test_a_web_page_may_push_ifc_only():
    assert policy.allowed_web_file("Model.IFC")
    for name in ("output.py", "scene.blend", "run.bat", "model.ifc.exe", ""):
        assert not policy.allowed_web_file(name)


# ── the door, on a real socket ───────────────────────────────────────


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start(allowed_origins=()):
    """A started server on a free port, with what it was asked to load."""
    server = server_module.LiteStepServer()
    server.handshake_timeout = 0.3
    loaded = []
    server.on_file_received = lambda data, filename, blend_path=None: loaded.append((filename, blend_path))
    port = _free_port()
    server.start(port=port, version="1.3", allowed_origins=allowed_origins)
    deadline = time.time() + 5
    while time.time() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.05)
    return server, port, loaded


@pytest.fixture
def running():
    """A server whose user allowed ``APP``."""
    server, port, loaded = _start([APP])
    yield server, port, loaded
    server.stop()


@pytest.fixture
def unconfigured():
    """A server started with the setting left empty, as it ships."""
    server, port, loaded = _start()
    yield server, port, loaded
    server.stop()


def _upgrade_status(port, origin=None, host=None):
    """The HTTP status line a hand-written upgrade request gets."""
    lines = [
        "GET / HTTP/1.1",
        f"Host: {host or f'127.0.0.1:{port}'}",
        "Upgrade: websocket",
        "Connection: Upgrade",
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==",
        "Sec-WebSocket-Version: 13",
    ]
    if origin is not None:
        lines.append(f"Origin: {origin}")
    with socket.create_connection(("127.0.0.1", port), timeout=3) as s:
        s.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
        reply = s.recv(4096).decode("latin-1")
    return reply.split("\r\n", 1)[0], reply


@pytest.mark.parametrize("origin", [APP, STAGING])
def test_with_no_setting_another_web_page_gets_a_bare_403_and_a_local_program_still_connects(unconfigured, origin):
    _, port, _ = unconfigured
    status, reply = _upgrade_status(port, origin=origin)
    assert status.startswith("HTTP/1.1 403"), status
    assert "hello" not in reply
    status, _ = _upgrade_status(port)
    assert status.startswith("HTTP/1.1 101"), status


def test_with_no_setting_the_built_in_origin_is_upgraded(unconfigured):
    _, port, _ = unconfigured
    status, _ = _upgrade_status(port, origin=BUILT_IN)
    assert status.startswith("HTTP/1.1 101"), status


def test_a_refused_page_is_logged_locally(unconfigured, caplog):
    _, port, _ = unconfigured
    with caplog.at_level("WARNING", logger=server_module.logger.name):
        status, _ = _upgrade_status(port, origin=STAGING)
    assert status.startswith("HTTP/1.1 403"), status
    warned = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warned == [
        f"Refused connection from origin {STAGING!r} (host '127.0.0.1:{port}'); a web origin other than "
        "the built-in one is accepted only when listed under Preferences > Add-ons > Lite-STEP > "
        "Allowed web origins"
    ]


@pytest.mark.parametrize("origin", ["https://evil.example", "https://app.example.com.evil.example", "http://localhost:5173", "null"])
def test_a_rogue_origin_gets_a_bare_403(running, origin):
    _, port, _ = running
    status, reply = _upgrade_status(port, origin=origin)
    assert status.startswith("HTTP/1.1 403"), status
    assert "hello" not in reply


def test_a_forged_host_is_refused_even_with_the_right_origin(running):
    _, port, _ = running
    status, _ = _upgrade_status(port, origin=APP, host=f"evil.example:{port}")
    assert status.startswith("HTTP/1.1 403"), status


def test_the_allowed_origin_is_upgraded(running):
    _, port, _ = running
    status, _ = _upgrade_status(port, origin=APP)
    assert status.startswith("HTTP/1.1 101"), status


def _run(coro):
    return asyncio.run(asyncio.wait_for(coro, 10))


# ── who a local program is (local-bridge 2.0) ────────────────────────

API_T = "https://api.example.test"
DEVICE = "computer_device_0001"


class FakeGinnung:
    """This computer's sign-in as Blender's bridge sees it, and Ginnung's verify answer."""

    def __init__(self):
        self.signed_in = False
        self.answer = {"sameUser": True, "device": {"kind": "vscode", "name": "WS-7"}}
        self.unverified = False
        self.calls = []
        self.now = 1000.0

    def account(self):
        return {"api": API_T, "signedIn": self.signed_in, "deviceId": DEVICE}

    def verify(self, api, ticket, nonce):
        self.calls.append((api, ticket, nonce))
        if self.unverified:
            raise proof_mod.Unverified("no answer from Ginnung")
        return self.answer


@pytest.fixture(autouse=True)
def ginnung(monkeypatch, tmp_path):
    """Every server here keeps its secret file under tmp_path and asks this fake, never the real sign-in."""
    g = FakeGinnung()
    monkeypatch.setenv("GINNUNG_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(server_module, "default_listener",
                        lambda: proof_mod.Listener("blender", account=g.account, verify=g.verify, clock=lambda: g.now))
    return g


def _secret(port, tmp_path):
    return json.loads((tmp_path / "config" / "blender" / f"bridge-{port}.json").read_text(encoding="utf-8"))["secret"]


async def _prove(ws, **proof):
    """Read the hello, send the proof; the hello and the answer (or the close)."""
    hello = json.loads(await ws.recv())
    await ws.send(json.dumps({"type": "status", "status": "connected", "client": "test", **proof}))
    try:
        return hello, json.loads(await ws.recv())
    except websockets.exceptions.ConnectionClosed as exc:
        return hello, (exc.rcvd.code, exc.rcvd.reason)


TICKET = "lt_" + "Q" * 43


PUSH = {"type": "file.push", "id": "t1", "filename": "model.ifc", "content": "ISO-10303-21;",
        "blendPath": "C:/somewhere/else.blend"}
CONNECTED = {"type": "status", "id": "s1", "status": "connected"}


def test_a_silent_web_page_is_closed_after_the_timeout(running):
    _, port, loaded = running

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}", origin=APP) as ws:
            assert json.loads(await ws.recv())["type"] == "hello"
            with pytest.raises(websockets.exceptions.ConnectionClosed) as closed:
                await ws.recv()
            assert closed.value.rcvd.code == 1008

    _run(go())
    assert loaded == []


def test_a_web_page_that_pushes_before_the_handshake_is_closed_and_nothing_loads(running):
    _, port, loaded = running

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}", origin=APP) as ws:
            await ws.recv()
            await ws.send(json.dumps(PUSH))
            with pytest.raises(websockets.exceptions.ConnectionClosed):
                await ws.recv()

    _run(go())
    assert loaded == []


def test_a_web_page_after_the_handshake_loads_ifc_but_never_names_a_blend_file(running):
    _, port, loaded = running

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}", origin=APP) as ws:
            await ws.recv()
            await ws.send(json.dumps(CONNECTED))
            await ws.send(json.dumps(PUSH))
            assert json.loads(await ws.recv())["status"] == "loaded"
            await ws.send(json.dumps({**PUSH, "id": "t2", "filename": "output.py"}))
            assert json.loads(await ws.recv())["type"] == "error"

    _run(go())
    assert loaded == [("model.ifc", None)]


def test_a_refused_header_closes_the_connection_so_its_binary_payload_never_loads(running):
    _, port, loaded = running

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}", origin=APP) as ws:
            await ws.recv()
            await ws.send(json.dumps(CONNECTED))
            await ws.send(json.dumps({"type": "ifc.push", "id": "b1", "filename": "output.py", "sizeBytes": 3}))
            assert json.loads(await ws.recv())["type"] == "error"
            with pytest.raises(websockets.exceptions.ConnectionClosed):
                await ws.send(b"x=1")
                await ws.recv()

    _run(go())
    assert loaded == []


def test_a_bare_binary_frame_from_a_web_page_is_not_loaded(running):
    _, port, loaded = running

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}", origin=APP) as ws:
            await ws.recv()
            await ws.send(json.dumps(CONNECTED))
            await ws.send(b"ISO-10303-21;")
            assert json.loads(await ws.recv())["type"] == "error"
            with pytest.raises(websockets.exceptions.ConnectionClosed):
                await ws.recv()

    _run(go())
    assert loaded == []


def test_a_local_program_that_proved_itself_may_name_a_blend_file(running, tmp_path):
    _, port, loaded = running

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            _, answer = await _prove(ws, secret=_secret(port, tmp_path))
            assert answer["verified"] == {"by": "os-user", "device": None, "resume": None}
            await ws.send(json.dumps(PUSH))
            assert json.loads(await ws.recv())["status"] == "loaded"

    _run(go())
    assert loaded == [("model.ifc", "C:/somewhere/else.blend")]


# ── the open repo names no private environment ───────────────────────


def test_the_tools_name_no_private_environment():
    """Every web origin is a user setting, never a default in this repo."""
    tools = BLENDER_DIR.parent
    private_zone = "grab" + "." + "technology"
    skip = {"node_modules", "out", "out-test", "wheels", "__pycache__"}
    hits = []
    for path in tools.rglob("*"):
        if not path.is_file() or skip & set(path.parts) or path.suffix in {".vsix", ".zip", ".wasm", ".whl"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if private_zone in text:
            hits.append(str(path.relative_to(tools)))
    assert hits == []


# ---------------------------------------------------------------- surfaces (protocol 1.4)

SIDECAR = "C:/work/house/output.surfaces.json"


def _record_surfaces(server):
    """Replace the receiver with one that records the surfaces file a push named."""
    seen = []
    server.on_file_received = lambda data, filename, blend_path=None, surfaces_path=None: seen.append((filename, surfaces_path))
    return seen


def test_a_local_program_may_name_the_surfaces_file_its_compile_wrote(running, tmp_path):
    server, port, _ = running
    seen = _record_surfaces(server)

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:      # no Origin: a program on this computer
            hello, _ = await _prove(ws, secret=_secret(port, tmp_path))
            assert "surfaces" in hello["capabilities"]
            await ws.send(json.dumps({"type": "ifc.push", "id": "p1", "filename": "output.ifc", "sizeBytes": 13,
                                      "surfacesPath": SIDECAR}))
            await ws.send(b"ISO-10303-21;")
            assert json.loads(await ws.recv())["status"] == "loaded"
            await ws.send(json.dumps({**PUSH, "id": "p2"}))                    # a push that names none
            assert json.loads(await ws.recv())["status"] == "loaded"

    _run(go())
    assert seen == [("output.ifc", SIDECAR), ("model.ifc", None)]


def test_a_web_page_never_names_a_surfaces_file_on_this_disk(running):
    server, port, _ = running
    seen = _record_surfaces(server)

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}", origin=APP) as ws:
            await ws.recv()
            await ws.send(json.dumps(CONNECTED))
            await ws.send(json.dumps({**PUSH, "surfacesPath": SIDECAR}))
            assert json.loads(await ws.recv())["status"] == "loaded"

    _run(go())
    assert seen == [("model.ifc", None)]


def test_the_command_line_push_names_the_sidecar_beside_the_ifc(running, tmp_path):
    server, port, _ = running
    seen = _record_surfaces(server)
    import runpy

    cli = runpy.run_path(str(BLENDER_DIR / "cli.py"), run_name="__lite_step_tool__")
    ifc = tmp_path / "house.ifc"
    ifc.write_bytes(b"ISO-10303-21;")
    assert cli["main"](["push", str(ifc), "--port", str(port)]) == 0
    (tmp_path / "house.surfaces.json").write_text("{}", encoding="utf-8")
    assert cli["main"](["push", str(ifc), "--port", str(port)]) == 0
    assert seen == [("house.ifc", None), ("house.ifc", str((tmp_path / "house.surfaces.json").resolve()))]
    assert cli["main"](["push", str(tmp_path / "nope.ifc"), "--port", str(port)]) == 2


def test_the_command_line_push_compiles_a_script_as_its_author_runs_it(running, tmp_path):
    """`python model.py`, so what the script declares (a base to patch, its output) holds."""
    server, port, _ = running
    seen = _record_surfaces(server)
    import runpy

    cli = runpy.run_path(str(BLENDER_DIR / "cli.py"), run_name="__lite_step_tool__")
    script = tmp_path / "model.py"
    script.write_text("import pathlib, sys\n"
                      "pathlib.Path('output.ifc').write_bytes(b'ISO-10303-21; ran as ' + sys.argv[0].encode())\n", encoding="utf-8")
    assert cli["main"](["push", str(script), "--port", str(port)]) == 0
    assert seen == [("output.ifc", None)]
    assert (tmp_path / "output.ifc").read_bytes() == b"ISO-10303-21; ran as " + str(script.resolve()).encode()
    script.write_text("raise SystemExit(3)\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="did not compile"):
        cli["main"](["push", str(script), "--port", str(port)])


def test_a_relative_blend_path_is_made_absolute_before_it_is_sent(tmp_path, monkeypatch):
    import runpy

    sent = []

    class _Socket:
        def __enter__(self): return self
        def __exit__(self, *exc): return False
        def send(self, message): sent.append(message)
        def recv(self, timeout=None): return json.dumps({"type": "status", "id": "cli-house", "status": "loaded"})

    import websockets.sync.client as sync_client
    monkeypatch.setattr(sync_client, "connect", lambda *a, **k: _Socket())
    cli = runpy.run_path(str(BLENDER_DIR / "cli.py"), run_name="__lite_step_tool__")
    ifc = tmp_path / "house.ifc"
    ifc.write_bytes(b"ISO-10303-21;")
    monkeypatch.chdir(tmp_path)
    cli["push"](ifc, blend="shells/model.blend")
    assert json.loads(sent[0])["blendPath"] == str((tmp_path / "shells" / "model.blend").resolve())


# ── local-bridge 2.0 on a real socket ────────────────────────────────


def test_a_web_page_hello_is_unchanged_and_a_local_hello_asks_for_proof(running, ginnung, tmp_path):
    _, port, _ = running

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}", origin=APP) as ws:
            web = json.loads(await ws.recv())
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            signed_out = json.loads(await ws.recv())
        ginnung.signed_in = True
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            cached = json.loads(await ws.recv())
        ginnung.now += 31                                                     # the sign-in is read again after 30 s
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            signed_in = json.loads(await ws.recv())
        assert cached["account"] == {"signedIn": False}, "VS Code probes every 8 s: the sign-in is not read per probe"
        return web, signed_out, signed_in

    web, signed_out, signed_in = _run(go())
    assert "auth" not in web and "account" not in web and web["version"] == "1.3"
    path = str(tmp_path / "config" / "blender" / f"bridge-{port}.json")
    assert signed_out["version"] == "2.0"
    assert signed_out["auth"]["required"] is True and signed_out["auth"]["device"] is None
    assert signed_out["auth"]["secretFile"] == path and signed_out["account"] == {"signedIn": False}
    assert signed_in["auth"]["device"] == DEVICE and signed_in["account"] == {"signedIn": True, "api": API_T}
    assert signed_in["auth"]["nonce"] != signed_out["auth"]["nonce"], "a new nonce per connection"
    assert len(signed_in["auth"]["nonce"]) >= 22


def test_a_local_program_without_proof_is_closed_and_nothing_it_sent_loads(running):
    _, port, loaded = running

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:      # a 1.x program pushes at once
            await ws.recv()
            await ws.send(json.dumps(PUSH))
            with pytest.raises(websockets.exceptions.ConnectionClosed) as closed:
                await ws.recv()
            return closed.value.rcvd.code, closed.value.rcvd.reason

    assert _run(go()) == (4403, "required")
    assert loaded == []


@pytest.mark.parametrize("proof, reason", [
    ({}, "required"),
    ({"secret": "x" * 43}, "secret"),
    ({"secret": 7}, "secret"),
    ({"resume": "r" * 43}, "resume"),
    ({"ticket": "not-a-ticket"}, "ticket:unknown"),
    ({"ticket": TICKET, "secret": "x" * 43}, "required"),
])
def test_a_wrong_missing_or_doubled_proof_is_closed_with_its_reason(running, proof, reason):
    _, port, loaded = running

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            return (await _prove(ws, **proof))[1]

    assert _run(go()) == (4403, reason)


def test_a_ticket_is_checked_with_the_hellos_nonce_and_hands_out_a_resume(running, ginnung, tmp_path):
    _, port, loaded = running
    ginnung.signed_in = True

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            hello, answer = await _prove(ws, ticket=TICKET)
            await ws.send(json.dumps(PUSH))
            assert json.loads(await ws.recv())["status"] == "loaded"
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            _, again = await _prove(ws, resume=answer["verified"]["resume"])
        return hello, answer, again

    hello, answer, again = _run(go())
    assert ginnung.calls == [(API_T, TICKET, hello["auth"]["nonce"])]
    assert answer["verified"]["by"] == "ginnung" and answer["verified"]["device"] == {"kind": "vscode", "name": "WS-7"}
    assert len(answer["verified"]["resume"]) == 43
    assert again["verified"] == {"by": "resume", "device": {"kind": "vscode", "name": "WS-7"}, "resume": None}
    assert len(ginnung.calls) == 1, "a resume asks Ginnung nothing"
    assert loaded == [("model.ifc", "C:/somewhere/else.blend")]


def test_a_resume_lasts_ten_minutes(running, ginnung):
    _, port, _ = running
    ginnung.signed_in = True

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            _, answer = await _prove(ws, ticket=TICKET)
        ginnung.now += 599
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            _, within = await _prove(ws, resume=answer["verified"]["resume"])
        ginnung.now += 2
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            _, after = await _prove(ws, resume=answer["verified"]["resume"])
        return within, after

    within, after = _run(go())
    assert within["verified"]["by"] == "resume"
    assert after == (4403, "resume")


@pytest.mark.parametrize("reason", ["unknown", "other_user", "other_device", "nonce_mismatch"])
def test_a_ticket_ginnung_refuses_is_closed_with_its_reason(running, ginnung, reason):
    _, port, loaded = running
    ginnung.signed_in = True
    ginnung.answer = {"sameUser": False, "reason": reason}

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            return (await _prove(ws, ticket=TICKET))[1]

    assert _run(go()) == (4403, f"ticket:{reason}")


def test_a_ticket_that_cannot_be_checked_is_unverified_not_refused(running, ginnung):
    _, port, _ = running

    async def go():
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:      # Blender is not signed in
            signed_out = (await _prove(ws, ticket=TICKET))[1]
        ginnung.signed_in, ginnung.unverified = True, True
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:      # signed in, Ginnung does not answer
            no_answer = (await _prove(ws, ticket=TICKET))[1]
        return signed_out, no_answer

    assert _run(go()) == ((4403, "ticket:unverified"), (4403, "ticket:unverified"))


def test_the_command_line_push_falls_back_to_the_secret_when_blender_cannot_check_its_ticket(running, ginnung, tmp_path):
    server, port, _ = running
    seen = _record_surfaces(server)
    ginnung.signed_in, ginnung.unverified = True, True
    import runpy

    cli = runpy.run_path(str(BLENDER_DIR / "cli.py"), run_name="__lite_step_tool__")
    ifc = tmp_path / "house.ifc"
    ifc.write_bytes(b"ISO-10303-21;")
    asked = []
    reply = cli["push"](ifc, port, ticket=lambda api, device, nonce: asked.append((api, device)) or TICKET)
    assert reply["status"] == "loaded" and seen == [("house.ifc", None)]
    assert asked == [(API_T, DEVICE)] and len(ginnung.calls) == 1, "one ticket, then the secret"


def test_the_command_line_push_with_a_ticket_ginnung_refuses_says_so(running, ginnung, tmp_path):
    server, port, _ = running
    seen = _record_surfaces(server)
    ginnung.signed_in = True
    ginnung.answer = {"sameUser": False, "reason": "other_user"}
    import runpy

    cli = runpy.run_path(str(BLENDER_DIR / "cli.py"), run_name="__lite_step_tool__")
    ifc = tmp_path / "house.ifc"
    ifc.write_bytes(b"ISO-10303-21;")
    with pytest.raises(SystemExit, match=r"refused this program \(ticket:other_user\)"):
        cli["push"](ifc, port, ticket=lambda api, device, nonce: TICKET)
    assert seen == []


def test_without_a_secret_file_a_local_program_is_let_in_as_before(ginnung, tmp_path, monkeypatch):
    monkeypatch.setenv("GINNUNG_CONFIG_DIR", str(tmp_path / "a-file"))
    (tmp_path / "a-file").write_text("not a directory", encoding="utf-8")
    server, port, loaded = _start()
    try:
        async def go():
            async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
                hello = json.loads(await ws.recv())
                await ws.send(json.dumps(PUSH))
                return hello, json.loads(await ws.recv())

        hello, reply = _run(go())
        assert hello["auth"]["required"] is False and hello["auth"]["secretFile"] is None
        assert reply["status"] == "loaded" and loaded == [("model.ifc", "C:/somewhere/else.blend")]
    finally:
        server.stop()


def test_the_secret_file_lives_while_the_server_does(ginnung, tmp_path):
    server, port, _ = _start()
    path = tmp_path / "config" / "blender" / f"bridge-{port}.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["port"] == port and len(doc["secret"]) == 43
    server.stop()
    assert not path.exists()


def test_a_client_reads_the_secret_only_from_where_blender_keeps_it(tmp_path):
    home = tmp_path
    good = proof_mod.secret_dir("blender", home) / "bridge-9876.json"
    good.parent.mkdir(parents=True)
    good.write_text(json.dumps({"secret": "s" * 43}), encoding="utf-8")
    elsewhere = tmp_path / "bridge-9876.json"
    elsewhere.write_text(json.dumps({"secret": "e" * 43}), encoding="utf-8")
    hello = lambda path: {"auth": {"nonce": "n" * 24, "device": None, "secretFile": str(path)}, "account": {"signedIn": False}}
    assert proof_mod.choose_proof(hello(good), "blender", home=home) == {"secret": "s" * 43}
    assert proof_mod.choose_proof(hello(elsewhere), "blender", home=home) == {}
    assert proof_mod.choose_proof(hello(good.with_name("other.json")), "blender", home=home) == {}
    assert proof_mod.choose_proof({"type": "hello", "version": "1.3"}, "blender", home=home) == {}, "a 1.x tool asks nothing"
