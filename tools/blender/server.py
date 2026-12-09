import asyncio
import http
import json
import threading
import logging
from typing import Iterable, Optional, Set, Callable
import websockets

from .origin_policy import LOCAL, WEB, allowed_web_file, check_upgrade, parse_allowlist
from .protocol import parse_message, build_hello, build_status, build_error, build_push, build_verified
from .local_proof import Listener, Refused, Unverified, REFUSED, VERIFY_TIMEOUT_S, who

logger = logging.getLogger(__name__)

#: How long a web page has to answer ``hello`` with ``status: "connected"``.
HANDSHAKE_TIMEOUT_S = 5.0

#: WebSocket close code for "you broke the rules" (RFC 6455 policy violation).
_POLICY_VIOLATION = 1008

#: The protocol a local program speaks (local-bridge 2.0: it proves who it is). A web page still gets ``_version``.
LOCAL_VERSION = "2.0"


def default_listener() -> Listener:
    """The add-on's own: this computer's sign-in through lite-step's auth tool (``ginnung.py``)."""
    from . import ginnung

    def account() -> dict:
        runner = ginnung.resolve_runner()
        return ginnung.status(runner) if runner else {}

    def verify(api: str, ticket: str, nonce: str) -> dict:
        runner = ginnung.resolve_runner()
        if runner is None:
            raise Unverified(ginnung.NO_RUNNER)
        try:
            return ginnung.verify_ticket(runner, api, ticket, nonce, timeout=VERIFY_TIMEOUT_S)
        except ginnung.GinnungError as exc:
            raise Unverified(str(exc)) from None

    return Listener("blender", account=account, verify=verify)


class LiteStepServer:
    def __init__(self):
        self.host = '127.0.0.1'
        self.port = 9876
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._server = None
        self.active_connections: Set[websockets.WebSocketServerProtocol] = set()
        self._version = "1.1"
        
        # Callback for when an IFC file is fully received
        self.on_file_received: Optional[Callable[[bytes, str], None]] = None
        
        self._incoming_state = {}
        self._stop_event = None
        self._allowlist = parse_allowlist()
        self.handshake_timeout = HANDSHAKE_TIMEOUT_S
        #: Who a local program is (local-bridge 2.0). Tests put their own here before ``start``.
        self.local_proof: Optional[Listener] = None

    @property
    def rejected_origins(self):
        """The user's allowed-origin entries that were ignored, with reasons."""
        return list(self._allowlist.rejected)

    def start(self, port: int, version: str, allowed_origins: Iterable[str] = ()) -> None:
        """Start the WebSocket server in a background thread.

        ``allowed_origins`` are the user's extra web origins, besides the
        built-in one (see ``origin_policy``). Invalid entries are ignored and
        reported.
        """
        if self.is_running():
            return
        self.port = port
        self._version = version
        self._allowlist = parse_allowlist(allowed_origins)
        for problem in self._allowlist.rejected:
            print(f"Lite-STEP: ignored allowed-origin entry {problem}")
            logger.warning("Ignored allowed-origin entry %s", problem)
        if self.local_proof is None:
            self.local_proof = default_listener()
        self.local_proof.open(port)
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def _run_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        
        async def serve_async():
            self._stop_event = asyncio.Event()
            async with websockets.serve(
                self._handler,
                self.host,
                self.port,
                max_size=100 * 1024 * 1024,
                process_request=self._process_request,
            ) as server:
                self._server = server
                print(f"Lite-STEP: Server listening on ws://{self.host}:{self.port}")
                logger.info(f"Lite-STEP server listening on ws://{self.host}:{self.port}")
                await self._stop_event.wait()

        try:
            self._loop.run_until_complete(serve_async())
        except (asyncio.CancelledError, KeyboardInterrupt):
            pass
        except Exception:
            logger.exception("Failed to start WebSocket server")
        finally:
            try:
                if self._loop and not self._loop.is_closed():
                    self._loop.close()
            except Exception:
                pass

    def stop(self) -> None:
        """Stop the WebSocket server and background thread."""
        if not self.is_running():
            return
        
        if self._loop and self._loop.is_running() and self._stop_event:
            self._loop.call_soon_threadsafe(self._stop_event.set)
        
        if self._thread:
            self._thread.join(timeout=2.0)
        
        self._thread = None
        self._loop = None
        self._server = None
        self._stop_event = None
        self.active_connections.clear()
        if self.local_proof is not None:
            self.local_proof.close()
        logger.info("Lite-STEP server stopped.")

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _process_request(self, connection, request):
        """Refuse an upgrade that is not allowed, before the socket exists.

        A bare 403: a refused page learns nothing about what listens here.
        The role (``local`` or ``web``) is kept on the connection.
        """
        try:
            host = request.headers.get("Host")
            origin = request.headers.get("Origin")
        except Exception:  # a repeated Host or Origin header
            host, origin = None, "invalid"
        role = check_upgrade(host, origin, self.port, self._allowlist)
        if role is None:
            logger.warning("Refused connection from origin %r (host %r); a web origin other than the built-in "
                           "one is accepted only when listed under Preferences > Add-ons > Lite-STEP > "
                           "Allowed web origins",
                           origin, host)
            return connection.respond(http.HTTPStatus.FORBIDDEN, "")
        connection.litestep_role = role
        return None

    async def _await_handshake(self, websocket) -> bool:
        """A web page must answer ``hello`` with ``status: "connected"``, in time, first."""
        try:
            first = await asyncio.wait_for(websocket.recv(), self.handshake_timeout)
            data = json.loads(first) if isinstance(first, str) else None
        except (asyncio.TimeoutError, ValueError):
            data = None
        if isinstance(data, dict) and data.get("type") == "status" and data.get("status") == "connected":
            return True
        await websocket.close(_POLICY_VIOLATION, "handshake first")
        return False

    async def _handler(self, websocket) -> None:
        """Handle individual WebSocket connections."""
        role = getattr(websocket, "litestep_role", None)
        if role is None:  # the upgrade check did not run: not allowed
            await websocket.close(_POLICY_VIOLATION, "not allowed")
            return
        logger.info(f"Client connected ({role}): {websocket.remote_address}")
        try:
            first = None
            if role == LOCAL:
                # local-bridge 2.0: a program on this computer proves who it is before anything is read.
                admitted, first = await self._admit_local(websocket)
                if not admitted:
                    return
            else:
                await websocket.send(build_hello(self._version))
                # A web page gets nothing more, and is not sent models, until it answers.
                if not await self._await_handshake(websocket):
                    return
            self.active_connections.add(websocket)
            if first is not None:  # a 1.x program let in without proof (no secret file): its push is read
                await self._dispatch(websocket, first)
            await self._message_loop(websocket)
        except websockets.exceptions.ConnectionClosed:
            logger.info(f"Client disconnected: {websocket.remote_address}")
        except Exception:
            logger.exception("WebSocket handler error")
        finally:
            self.active_connections.discard(websocket)
            if websocket in self._incoming_state:
                del self._incoming_state[websocket]

    async def _admit_local(self, websocket):
        """Hello with a nonce, then the client's proof: (admitted, a first frame still to handle or None).

        A refusal closes with 4403 and the reason (local-bridge 2.0), and nothing the client sent is read further.
        """
        proof = self.local_proof
        loop = asyncio.get_running_loop()
        nonce, fields = await loop.run_in_executor(None, proof.hello_fields)
        await websocket.send(build_hello(LOCAL_VERSION, fields))
        try:
            raw = await asyncio.wait_for(websocket.recv(), self.handshake_timeout)
        except asyncio.TimeoutError:
            raw = None
        frame = None
        if isinstance(raw, str):
            try:
                frame = json.loads(raw)
            except ValueError:
                frame = None
        if raw is None and not proof.required:
            print("Lite-STEP: a local program connected without proof (no local secret file); let in")
            return True, None
        api = fields["account"].get("api")
        try:
            verified = await asyncio.wait_for(loop.run_in_executor(None, proof.check, frame, nonce, api),
                                              VERIFY_TIMEOUT_S + 1)
        except Refused as exc:
            print(f"Lite-STEP: refused a local program ({exc.reason})")
            logger.warning("Refused a local program: %s", exc.reason)
            await websocket.close(REFUSED, exc.reason)
            return False, None
        except asyncio.TimeoutError:
            print("Lite-STEP: a local program's Ginnung ticket could not be checked in time")
            await websocket.close(REFUSED, "ticket:unverified")
            return False, None
        client = frame.get("client") if isinstance(frame, dict) else None
        print(f"Lite-STEP: local program connected: {who(verified, client)} (verified by {verified['by']})")
        if Listener.is_proof_frame(frame):
            await websocket.send(build_verified(verified))
            return True, None
        # Not required (no secret file) and the client pushed at once, as a 1.x program does.
        return True, raw

    async def _dispatch(self, websocket, msg) -> None:
        if isinstance(msg, str):
            try:
                data = parse_message(msg)
                await self._handle_json_message(websocket, data)
            except Exception as e:
                logger.exception("Error handling message")
                await websocket.send(build_error(None, str(e)))
        elif isinstance(msg, bytes):
            await self._handle_binary_message(websocket, msg)

    async def _message_loop(self, websocket) -> None:
        async for msg in websocket:
            if isinstance(msg, str):
                # JSON Text Frame
                try:
                    data = parse_message(msg)
                    await self._handle_json_message(websocket, data)
                except Exception as e:
                    logger.exception("Error handling message")
                    await websocket.send(build_error(None, str(e)))
            elif isinstance(msg, bytes):
                # Binary Frame (IFC data)
                await self._handle_binary_message(websocket, msg)

    async def _handle_json_message(self, websocket, data: dict) -> None:
        msg_type = data.get("type")
        msg_id = data.get("id", "unknown")

        if msg_type in ("ifc.push", "file.push"):
            await self._handle_push(websocket, data, msg_id)
        elif msg_type == "status":
            print(f"Lite-STEP: Received status update for {msg_id}: {data.get('status')}")
            logger.info(f"Received status update for {msg_id}: {data.get('status')}")

    async def _refuse(self, websocket, msg_id, reason: str) -> None:
        """Answer a refused push with an error, then close: a web page that
        breaks the rules gets no second frame read, so a binary payload that
        follows a refused header can never be loaded."""
        logger.warning("Refused a push from a web page: %s", reason)
        try:
            await websocket.send(build_error(msg_id, reason))
        finally:
            await websocket.close(_POLICY_VIOLATION, "refused")

    async def _handle_push(self, websocket, data: dict, msg_id) -> None:
        filename = data.get("filename") or "import.ifc"
        content = data.get("content")
        blend_path = data.get("blendPath") or data.get("blend_path")
        # Protocol 1.4: a local program may name the surfaces sidecar its compile
        # wrote (an absolute path on this disk); the textures lie beside it.
        surfaces_path = data.get("surfacesPath")
        if getattr(websocket, "litestep_role", None) == WEB:
            # A web page may not name a file on this disk for Blender to
            # open or read, and may push IFC only.
            blend_path = None
            surfaces_path = None
            if not allowed_web_file(filename):
                await self._refuse(websocket, msg_id, "Only .ifc files are accepted")
                return

        if content:
            # Protocol 1.1: Inline text content
            print(f"Lite-STEP: Received inline model '{filename}' ({len(content)} chars)")
            await self._load(websocket, content.encode("utf-8"), filename, blend_path, msg_id, surfaces_path)
            return

        # Protocol 1.0: Expect binary payload frame next
        self._incoming_state[websocket] = {
            "id": msg_id,
            "filename": filename,
            "blend_path": blend_path,
            "surfaces_path": surfaces_path,
            "sizeBytes": data.get("sizeBytes", 0)
        }
        print(f"Lite-STEP: Prepared to receive binary IFC '{filename}' ({data.get('sizeBytes', 0)} bytes)")
        logger.info(f"Prepared to receive IFC '{filename}' ({data.get('sizeBytes')} bytes)")

    async def _load(self, websocket, payload: bytes, filename: str, blend_path, msg_id, surfaces_path=None) -> None:
        if not self.on_file_received:
            return
        try:
            if surfaces_path:
                self.on_file_received(payload, filename, blend_path=blend_path, surfaces_path=surfaces_path)
            else:
                self.on_file_received(payload, filename, blend_path=blend_path)
            await websocket.send(build_status(msg_id, "loaded"))
            print(f"Lite-STEP: Sent status ack 'loaded' for {msg_id}")
        except Exception as e:
            print(f"Lite-STEP: Error loading received model: {e}")
            logger.exception("Error loading received model")
            await websocket.send(build_error(msg_id, f"Load failed: {str(e)}"))

    async def _handle_binary_message(self, websocket, msg: bytes) -> None:
        state = self._incoming_state.pop(websocket, None)
        if not state:
            if getattr(websocket, "litestep_role", None) == WEB:
                # A web page must announce a binary frame with a header that
                # passed the checks above; a bare one is not loaded.
                await self._refuse(websocket, None, "A binary frame needs an ifc.push header first")
                return
            filename = "output.ifc"
            msg_id = "binary-push"
            blend_path = None
            surfaces_path = None
            print(f"Lite-STEP: Received binary frame ({len(msg)} bytes) without prior control header. Loading as {filename}...")
        else:
            filename = state["filename"]
            msg_id = state["id"]
            blend_path = state.get("blend_path")
            surfaces_path = state.get("surfaces_path")
            print(f"Lite-STEP: Received binary frame for '{filename}', size: {len(msg)} bytes.")
            logger.info(f"Received binary frame for '{filename}', size: {len(msg)} bytes.")

        await self._load(websocket, msg, filename, blend_path, msg_id, surfaces_path)

    def send_ifc_to_clients(self, ifc_bytes: bytes, filename: str) -> None:
        """Send an IFC file to all connected clients."""
        if not self.is_running() or not self._loop:
            logger.warning("Cannot send IFC, server is not running.")
            return

        async def _send() -> None:
            import uuid
            msg_id = str(uuid.uuid4())
            push_msg = build_push(msg_id, "to-client", filename, len(ifc_bytes))
            
            for ws in self.active_connections.copy():
                try:
                    await ws.send(push_msg)
                    await ws.send(ifc_bytes)
                    logger.info(f"Sent IFC '{filename}' to {ws.remote_address}")
                except Exception:
                    logger.exception(f"Error sending to client {ws.remote_address}")

        asyncio.run_coroutine_threadsafe(_send(), self._loop)

# Global singleton instance
server_instance = LiteStepServer()
