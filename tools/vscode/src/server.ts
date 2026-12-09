/**
 * WebSocket server for Lite-STEP sync.
 *
 * Runs on 127.0.0.1 (configurable port, default 9877).
 * Implements the file push/pull protocol:
 *   hello → file.push / ifc.push / status / error
 *
 * Who may connect, and the strict handshake for web pages, live in
 * `origin-policy.ts` and `bridge-gate.ts`.
 */


import type { IncomingMessage } from "node:http";
import { WebSocketServer, WebSocket, RawData } from "ws";
import { ClientGate, makeVerifyClient, roleOf } from "./bridge-gate";
import { allowedFile, parseAllowlist, type Allowlist } from "./origin-policy";
import { OutstandingBatches, type ModelPair } from "./batches";
import { parseIssueSubmitted, type IssueSubmitted } from "./issue-submitted";
import { BridgeProofListener, BridgeRefused, REFUSED, whoIs } from "./bridge-proof";
import {
  buildHello,
  buildLocalHello,
  buildVerified,
  buildStatus,
  buildError,
  buildPush,
  parseMessage,
  type ProtocolMessage,
} from "./protocol";

export interface IncomingFile {
  id: string;
  filename: string;
  sizeBytes: number;
  data: Buffer;
}

export type OnFileReceived = (file: IncomingFile) => void;

/** A validated `issue.submitted` from a local program (local-bridge, 2026-11-30). */
export type OnIssueSubmitted = (issue: IssueSubmitted) => void;

/**
 * What the server needs from whatever runs it: VS Code (`vscode-host.ts`) or
 * the headless `bridge-cli.ts` the cross-service e2e test starts. Keeping
 * `vscode` out of this file is what lets that test run the real server.
 */
export interface ServerHost {
  /** The user's extra web origins (`litestep.allowedOrigins`), besides the built-in one. */
  allowedOrigins(): readonly unknown[];
  warn(message: string): void;
  error(message: string): void;
  /** Show the server's state (the status bar in VS Code). */
  showStatus(text: string, tooltip: string): void;
  /**
   * Who a local program is (local-bridge 2.0): this computer's sign-in and the local secret file. Without one, a
   * local program is let in unproven, as in 1.x (tests of the web side only).
   */
  localProof?: BridgeProofListener;
}

/** A local connection between its hello and its proof (local-bridge 2.0). */
interface LocalPending {
  nonce: string | null;
  api: string | null;
  checking: boolean;
}

export interface Disposable {
  dispose(): void;
}

export class LiteStepServer {
  private _wss: WebSocketServer | null = null;
  private readonly _clients: Set<WebSocket> = new Set();
  private _port: number;
  private _onFileReceived: OnFileReceived | null = null;
  private _onIssueSubmitted: OnIssueSubmitted | null = null;
  private readonly _gate = new ClientGate();
  private _allowlist: Allowlist = parseAllowlist([]);
  /** `/delete:all` batches still owed to the pages that ran them (`batches.ts`). */
  private readonly _outstanding = new OutstandingBatches();
  /** What each page said it can do, from its `status: "connected"`. */
  private readonly _capabilities = new Map<WebSocket, string[]>();
  /** Local programs that have not proved who they are yet. */
  private readonly _pending = new Map<WebSocket, LocalPending>();
  /** Who each proved local program is, for the log and the status bar. */
  private readonly _who = new Map<WebSocket, string>();

  /** Per-client state for incoming binary frames */
  private readonly _incomingState: Map<
    WebSocket,
    { id: string; filename: string; sizeBytes: number }
  > = new Map();

  private readonly _host: ServerHost;
  private readonly _heartbeatIntervals: Map<WebSocket, ReturnType<typeof setInterval>> =
    new Map();
  private readonly _statusListeners = new Set<() => void>();

  /** Called whenever the server starts, stops, or a client comes or goes. */
  onDidChangeStatus(listener: () => void): Disposable {
    this._statusListeners.add(listener);
    return { dispose: () => this._statusListeners.delete(listener) };
  }

  constructor(host: ServerHost, port: number = 9877) {
    this._host = host;
    this._port = port;
    this._updateStatusBar();
  }

  get port(): number {
    return this._port;
  }

  get clientCount(): number {
    return this._clients.size;
  }

  get isRunning(): boolean {
    return this._wss !== null;
  }

  set onFileReceived(cb: OnFileReceived | null) {
    this._onFileReceived = cb;
  }

  set onIssueSubmitted(cb: OnIssueSubmitted | null) {
    this._onIssueSubmitted = cb;
  }

  start(port?: number): void {
    if (this._wss) {
      return;
    }

    if (port !== undefined) {
      this._port = port;
    }

    this._allowlist = parseAllowlist(this._host.allowedOrigins());
    const ignored = this._allowlist.rejected;
    if (ignored.length > 0) {
      this._host.warn(
        `Lite-STEP: ignored ${ignored.length} entr${ignored.length === 1 ? "y" : "ies"} in litestep.allowedOrigins. ${ignored.join("; ")}`
      );
    }

    this._host.localProof?.open(this._port);
    this._wss = new WebSocketServer({
      host: "127.0.0.1",
      port: this._port,
      maxPayload: 100 * 1024 * 1024,
      verifyClient: makeVerifyClient(this._allowlist, this._port),
    });

    this._wss.on("connection", (ws, req) => this._handleConnection(ws, req));

    this._wss.on("error", (err) => {
      this._host.error(`Lite-STEP server error: ${err.message}`);
    });

    this._wss.on("listening", () => {
      console.log(`[Lite-STEP] Server listening on ws://127.0.0.1:${this._port}`);
      this._updateStatusBar();
    });
  }

  stop(): void {
    if (!this._wss) {
      return;
    }

    for (const interval of this._heartbeatIntervals.values()) {
      clearInterval(interval);
    }
    this._heartbeatIntervals.clear();

    for (const ws of this._clients) {
      try {
        ws.close(1000, "Server shutting down");
      } catch {
        // ignore
      }
    }
    this._clients.clear();
    this._incomingState.clear();
    this._gate.clear();
    this._pending.clear();
    this._who.clear();
    this._host.localProof?.close();

    this._wss.close();
    this._wss = null;

    console.log("[Lite-STEP] Server stopped");
    this._updateStatusBar();
  }

  /** Current active model pair (output.py and output.ifc) */

  /** The command a page runs to open a new project (local-bridge 1.4). */
  static readonly NEW_PROJECT_COMMAND = "/new:project";

  private _newBatchId(): string {
    return `vsc-batch-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  }

  /**
   * Push: the pair, no command, to every connected page (local-bridge 1.4).
   * Each page replaces its current project's model with it. Returns false,
   * and sends nothing, when no page is connected: a push is a user action
   * that reaches a page now or fails.
   */
  pushModel(
    pyContent: string,
    ifcContent: string,
    pyFilename: string = "output.py",
    ifcFilename: string = "output.ifc"
  ): boolean {
    const recipients = this._readyClients();
    if (recipients.length === 0) {
      console.log("[Lite-STEP] No clients connected; nothing pushed.");
      return false;
    }
    const pair: ModelPair = { pyContent, pyFilename, ifcContent, ifcFilename };
    const batchId = this._newBatchId();
    for (const ws of recipients) {
      this._sendModelPair(ws, pair, batchId);
    }
    console.log(`[Lite-STEP] Pushed '${pyFilename}' and '${ifcFilename}' to ${recipients.length} page(s) (batch ${batchId}).`);
    return true;
  }

  /**
   * Push as New Project: ask each connected page that can to open a new
   * project named `projectName`; the pair follows when the new project's
   * page asks for this batch by id (local-bridge 1.4).
   *
   * `"not-connected"`: no page at all. `"unsupported"`: pages are connected,
   * but none advertised `new:project`.
   */
  pushAsNewProject(
    pyContent: string,
    ifcContent: string,
    projectName: string,
    pyFilename: string = "output.py",
    ifcFilename: string = "output.ifc"
  ): "sent" | "not-connected" | "unsupported" {
    const ready = this._readyClients();
    if (ready.length === 0) {
      return "not-connected";
    }
    const recipients = ready.filter((ws) => (this._capabilities.get(ws) ?? []).includes("new:project"));
    if (recipients.length === 0) {
      return "unsupported";
    }
    for (const id of this._outstanding.dropExpired()) {
      console.warn(`[Lite-STEP] Batch ${id} was not asked for within two minutes; dropped.`);
    }
    const batchId = this._newBatchId();
    this._outstanding.add(batchId, { pyContent, pyFilename, ifcContent, ifcFilename }, recipients.length);
    // ONE frame: the command rides on the .py (the frame needs `content`;
    // the page does not load it). The .ifc is not sent here, or it would
    // land in the current project before the page moves.
    const frame = JSON.stringify({
      type: "file.push",
      version: "1.4",
      id: `newproj-${Date.now()}`,
      direction: "to-client",
      filename: pyFilename,
      fileType: "python",
      content: pyContent,
      sizeBytes: Buffer.byteLength(pyContent, "utf-8"),
      command: LiteStepServer.NEW_PROJECT_COMMAND,
      projectName,
      batchId,
    });
    for (const ws of recipients) {
      try {
        ws.send(frame);
      } catch (e) {
        console.error(`[Lite-STEP] Failed to send the new-project push: ${e}`);
      }
    }
    console.log(`[Lite-STEP] Asked ${recipients.length} page(s) to open project '${projectName}' (batch ${batchId}).`);
    return "sent";
  }

  /** Send a model pair to a client, as one batch (no command). */
  private _sendModelPair(ws: WebSocket, pair: ModelPair, batchId: string = this._newBatchId()): void {
    const { pyContent, pyFilename, ifcContent, ifcFilename } = pair;

    try {
      const pyPush = JSON.stringify({
        type: "file.push",
        version: "1.4",
        id: `pair-py-${Date.now()}`,
        direction: "to-client",
        filename: pyFilename,
        fileType: "python",
        content: pyContent,
        batchId,
      });
      ws.send(pyPush);
      console.log(`[Lite-STEP] Sent Python model '${pyFilename}' to client.`);

      const ifcPush = JSON.stringify({
        type: "file.push",
        version: "1.4",
        id: `pair-ifc-${Date.now()}`,
        direction: "to-client",
        filename: ifcFilename,
        fileType: "ifc",
        content: ifcContent,
        batchId,
      });
      ws.send(ifcPush);
      console.log(`[Lite-STEP] Sent IFC model '${ifcFilename}' to client.`);
    } catch (e) {
      console.error(`[Lite-STEP] Failed sending model pair to client: ${e}`);
    }
  }

  dispose(): void {
    this.stop();
  }

  /** Send raw text message to all connected clients */
  private _broadcast(text: string): void {
    for (const ws of this._readyClients()) {
      if (ws.readyState === WebSocket.OPEN) {
        try {
          ws.send(text);
        } catch (e) {
          console.error(`[Lite-STEP] Error sending to client: ${e}`);
        }
      }
    }
  }

  /** Push an IFC file to all connected clients */
  pushIfc(ifcBytes: Buffer, filename: string = "model.ifc"): void {
    const id = `vsc-ifc-${Date.now()}`;
    const pushMsg = buildPush(id, "to-client", filename, ifcBytes.length);

    for (const ws of this._readyClients()) {
      if (ws.readyState === WebSocket.OPEN) {
        try {
          ws.send(pushMsg);
          ws.send(ifcBytes);
          console.log(`[Lite-STEP] Pushed IFC '${filename}' (${ifcBytes.length} bytes)`);
        } catch (e) {
          console.error(`[Lite-STEP] Error pushing IFC: ${e}`);
        }
      }
    }
  }

  /** Push a Python or IFC file inline to all connected clients */
  pushFile(
    filename: string,
    content: string,
    options?: {
      fileType?: "python" | "ifc";
      batchId?: string;
      clearExisting?: boolean;
      overwrite?: boolean;
      command?: string;
    }
  ): void {
    const id = `vsc-file-${Date.now()}`;
    const pushMsg = buildPush(
      id,
      "to-client",
      filename,
      content.length,
      content,
      options
    );

    this._broadcast(pushMsg);
    console.log(
      `[Lite-STEP] Pushed inline file '${filename}' (${content.length} chars)`
    );
  }

  /** Clients that completed the handshake: the only ones a push may reach. */
  private _readyClients(): WebSocket[] {
    return [...this._clients].filter((ws) => this._gate.isReady(ws));
  }

  private _handleConnection(ws: WebSocket, req: IncomingMessage): void {
    // verifyClient already refused anything without a role; a null here would
    // mean the two checks disagree, and the safe reading is "not allowed".
    const role = roleOf(req, this._port, this._allowlist);
    if (role === null) {
      ws.close(1008, "not allowed");
      return;
    }
    const origin = typeof req.headers.origin === "string" ? req.headers.origin : null;
    const proof = role === "local" ? this._host.localProof : undefined;
    // A local program proves who it is before anything it sends is read (local-bridge 2.0); with no secret file
    // to prove with, it is let in as 1.x let it in, and its first frame decides.
    this._gate.admit(ws, role, origin, proof ? !proof.required : true);
    this._clients.add(ws);
    console.log(
      `[Lite-STEP] Client connected (${role}). Total clients: ${this._clients.size}`
    );

    if (proof) {
      const pending: LocalPending = { nonce: null, api: null, checking: false };
      this._pending.set(ws, pending);
      void proof.helloFields().then(({ nonce, api, fields }) => {
        pending.nonce = nonce;
        pending.api = api;
        if (ws.readyState === WebSocket.OPEN) ws.send(buildLocalHello(fields));
      }, (e) => {
        console.error(`[Lite-STEP] Error building the local hello: ${e}`);
        ws.close(1011, "hello");
      });
    } else {
      try {
        ws.send(buildHello());
      } catch (e) {
        console.error(`[Lite-STEP] Error sending hello: ${e}`);
      }
    }

    // Ping/pong heartbeat
    const pingInterval = setInterval(() => {
      if (ws.readyState === WebSocket.OPEN) {
        ws.ping();
      }
    }, 30_000);
    this._heartbeatIntervals.set(ws, pingInterval);

    ws.on("message", (data: RawData, isBinary: boolean) => {
      if (isBinary) {
        this._handleBinary(ws, data as Buffer);
      } else {
        this._handleText(ws, data.toString());
      }
    });

    ws.on("close", () => {
      this._pending.delete(ws);
      this._who.delete(ws);
      this._clients.delete(ws);
      this._incomingState.delete(ws);
      this._gate.release(ws);
      this._capabilities.delete(ws);
      const interval = this._heartbeatIntervals.get(ws);
      if (interval) {
        clearInterval(interval);
        this._heartbeatIntervals.delete(ws);
      }
      console.log(
        `[Lite-STEP] Client disconnected. Total clients: ${this._clients.size}`
      );
      this._updateStatusBar();
    });

    ws.on("error", (err) => {
      console.error(`[Lite-STEP] Client error: ${err.message}`);
    });

    this._updateStatusBar();
  }

  private _handlePushMessage(ws: WebSocket, msg: ProtocolMessage & { type: "file.push" | "ifc.push" }): void {
    if (msg.direction !== "to-vscode" && msg.direction !== "to-blender") {
      return;
    }
    const filename = msg.filename || "pushed_file.py";
    if (!allowedFile(filename, msg.fileType)) {
      console.warn(`[Lite-STEP] Refused pushed file '${filename}': only .py and .ifc are carried`);
      ws.send(buildError(msg.id, "Only .py and .ifc files are accepted"));
      return;
    }
    if (msg.content) {
      this._handleInlineFile(ws, msg.id, filename, msg.content, msg.sizeBytes);
    } else {
      this._incomingState.set(ws, {
        id: msg.id,
        filename,
        sizeBytes: msg.sizeBytes,
      });
      console.log(`[Lite-STEP] Expecting file '${filename}' (${msg.sizeBytes} bytes)`);
    }
  }

  private _handleInlineFile(ws: WebSocket, id: string, filename: string, content: string, sizeBytes?: number): void {
    try {
      if (this._onFileReceived) {
        this._onFileReceived({
          id,
          filename,
          sizeBytes: sizeBytes || content.length,
          data: Buffer.from(content, "utf-8"),
        });
      }
      ws.send(buildStatus(id, "loaded"));
    } catch (e) {
      console.error(`[Lite-STEP] Error handling inline file: ${e}`);
      ws.send(buildError(id, `Load failed: ${e}`));
    }
  }

  private _handleStatusMessage(ws: WebSocket, msg: ProtocolMessage & { type: "status" }): void {
    console.log(`[Lite-STEP] Status for ${msg.id}: ${msg.status}`);
    if (msg.status === "connected") {
      this._capabilities.set(ws, Array.isArray(msg.capabilities) ? msg.capabilities.filter((c): c is string => typeof c === "string") : []);
      console.log(
        `[Lite-STEP] Web client connected handshake (capabilities: ${JSON.stringify(msg.capabilities || [])})`
      );
      this._updateStatusBar();
      // Protocol 1.2: a connection is not a request for the model. The one
      // re-send is the batch whose /delete:all this client ran, asked for by
      // id, once, within two minutes.
      if (msg.wantsModel !== true) {
        return;
      }
      const pair = this._outstanding.claim(msg.awaitingBatchId);
      if (pair) {
        this._sendModelPair(ws, pair);
      } else {
        console.warn(
          `[Lite-STEP] Client asked for batch ${JSON.stringify(msg.awaitingBatchId)}, which is not in flight; nothing sent`
        );
      }
    }
  }

  /**
   * A local program's first frame (local-bridge 2.0): its proof. A refusal closes 4403 with the reason; nothing else
   * it sent is read. Not required (no secret file) and not a proof frame: a 1.x program, let in, its frame handled.
   */
  private _proveLocal(ws: WebSocket, raw: string | null, pending: LocalPending): boolean {
    const proof = this._host.localProof as BridgeProofListener;
    if (pending.checking || pending.nonce === null) {
      ws.close(REFUSED, "required");          // a second frame before the answer, or one before the hello
      return false;
    }
    let frame: unknown = null;
    try {
      frame = raw === null ? null : JSON.parse(raw);
    } catch {
      frame = null;
    }
    const isProof = BridgeProofListener.isProofFrame(frame);
    if (!isProof && !proof.required) {
      this._pending.delete(ws);
      this._gate.markReady(ws);
      console.warn("[Lite-STEP] a local program connected without proof (no local secret file); let in");
      return true;
    }
    pending.checking = true;
    this._gate.stopTimer(ws);
    void proof.check(frame, pending.nonce, pending.api).then((verified) => {
      this._pending.delete(ws);
      if (ws.readyState !== WebSocket.OPEN) return;
      const client = (frame as Record<string, unknown> | null)?.client;
      const who = whoIs(verified, client);
      this._who.set(ws, who);
      console.log(`[Lite-STEP] local program connected: ${who} (verified by ${verified.by})`);
      this._gate.markReady(ws);
      ws.send(buildVerified(verified));
      this._updateStatusBar();
    }, (e) => {
      const reason = e instanceof BridgeRefused ? e.reason : "required";
      console.warn(`[Lite-STEP] refused a local program (${reason})`);
      ws.close(REFUSED, reason);
    });
    return false;
  }

  private _handleText(ws: WebSocket, raw: string): void {
    const pending = this._pending.get(ws);
    if (pending && !this._proveLocal(ws, raw, pending)) {
      return;
    }
    try {
      const msg: ProtocolMessage = parseMessage(raw);
      const status = msg.type === "status" ? msg.status : undefined;
      if (!this._gate.accept(ws, msg.type, status)) {
        return;
      }
      if ((msg as { type: string }).type === "issue.submitted") {
        this._handleIssueSubmitted(ws, msg);
        return;
      }
      switch (msg.type) {
        case "file.push":
        case "ifc.push":
          this._handlePushMessage(ws, msg);
          break;
        case "status":
          this._handleStatusMessage(ws, msg);
          break;
        case "hello":
          console.log("[Lite-STEP] Received hello-ack from client");
          break;
        case "error": {
          // A page refused something we sent (local-bridge 1.4), e.g. a
          // new project it could not open. Say so to the user.
          const text = msg.error ?? msg.message ?? "unknown error";
          console.warn(`[Lite-STEP] The web page refused push ${String(msg.id)}: ${text}`);
          this._host.warn(`Lite-STEP: the web page did not accept the push: ${text}`);
          break;
        }
      }
    } catch (e) {
      console.error(`[Lite-STEP] Error parsing message: ${e}`);
      ws.send(buildError(null, `Parse error: ${e}`));
    }
  }

  /**
   * `issue.submitted`: only a local program (the native app) may send it, and
   * only with exactly the contract's fields. A refusal is an error frame and a
   * log line; nothing reaches the user.
   */
  private _handleIssueSubmitted(ws: WebSocket, msg: unknown): void {
    if (this._gate.roleFor(ws) !== "local") {
      console.warn("[Lite-STEP] Refused issue.submitted from a web page: only a local program may send it");
      ws.send(buildError(null, "issue.submitted is accepted from local programs only"));
      return;
    }
    let issue: IssueSubmitted;
    try {
      issue = parseIssueSubmitted(msg);
    } catch (e) {
      const reason = e instanceof Error ? e.message : String(e);
      console.warn(`[Lite-STEP] Refused issue.submitted: ${reason}`);
      ws.send(buildError(null, `Refused: ${reason}`));
      return;
    }
    console.log(`[Lite-STEP] issue.submitted: project ${issue.project}, topic ${issue.topic}`);
    if (!this._onIssueSubmitted) {
      console.warn("[Lite-STEP] issue.submitted received, but nothing is listening for it; dropped");
      return;
    }
    try {
      this._onIssueSubmitted(issue);
    } catch (e) {
      console.error(`[Lite-STEP] issue.submitted handler failed: ${e}`);
    }
  }

  private _handleBinary(ws: WebSocket, data: Buffer): void {
    const pending = this._pending.get(ws);
    if (pending && !this._proveLocal(ws, null, pending)) {
      return;
    }
    if (!this._gate.accept(ws, null)) {
      return;
    }
    const state = this._incomingState.get(ws);
    if (!state) {
      console.warn(
        "[Lite-STEP] Unexpected binary frame without prior control message"
      );
      return;
    }
    this._incomingState.delete(ws);

    console.log(
      `[Lite-STEP] Received file '${state.filename}', ${data.length} bytes`
    );

    if (this._onFileReceived) {
      try {
        this._onFileReceived({
          id: state.id,
          filename: state.filename,
          sizeBytes: state.sizeBytes,
          data,
        });
        ws.send(buildStatus(state.id, "loaded"));
      } catch (e) {
        console.error(`[Lite-STEP] Error processing file: ${e}`);
        ws.send(buildError(state.id, `Load failed: ${e}`));
      }
    }
  }

  private _updateStatusBar(): void {
    let text: string;
    let tooltip: string;
    if (this._wss) {
      const count = this._clients.size;
      if (count > 0) {
        const origins = this._gate.webOrigins();
        text = `$(check) Lite-STEP: ${count} client${count > 1 ? "s" : ""}`;
        tooltip =
          `Lite-STEP server running on port ${this._port} — ${count} connected` +
          (origins.length > 0 ? ` (${origins.join(", ")})` : "");
      } else {
        text = `$(radio-tower) Lite-STEP: Listening`;
        tooltip = `Lite-STEP server listening on port ${this._port}`;
      }
    } else {
      text = `$(circle-slash) Lite-STEP: Off`;
      tooltip = "Lite-STEP server is not running";
    }
    this._host.showStatus(text, tooltip);
    for (const listener of this._statusListeners) {
      try {
        listener();
      } catch (e) {
        console.error(`[Lite-STEP] status listener failed: ${e}`);
      }
    }
  }
}
