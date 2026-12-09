import { describe, test } from "node:test";
import assert from "node:assert/strict";
import { WebSocketServer } from "ws";
import {
  NativeCommandError,
  NativeConnectionError,
  NativeSession,
  type ProjectOpened,
  asEvidenceList,
  asEvidenceOpened,
  asProjectOpened,
  asSimResults,
  describeOpened,
  nativeProtocolOk,
  nativeStartCommand,
  parseDatumChoice,
  probeNative,
} from "../src/native-client";

type Handler = (msg: any) => object | null;

/** A stand-in for the app: greets with `protocol`, answers each command through `handler`. */
async function fakeApp(protocol: unknown, handler: Handler): Promise<{ port: number; seen: any[]; close: () => Promise<void> }> {
  const seen: any[] = [];
  const wss = new WebSocketServer({ host: "127.0.0.1", port: 0 });
  await new Promise<void>((r) => wss.once("listening", () => r()));
  wss.on("connection", (ws) => {
    ws.send(JSON.stringify({ event: "hello", protocol, mode: "render" }));
    ws.on("message", (data) => {
      const msg = JSON.parse(data.toString());
      seen.push(msg);
      const reply = msg.cmd === "hello" ? { ok: true, result: {} } : handler(msg);
      if (reply) ws.send(JSON.stringify({ id: msg.id, ...reply }));
    });
  });
  return {
    port: (wss.address() as { port: number }).port,
    seen,
    close: () => new Promise<void>((r) => { for (const c of wss.clients) c.terminate(); wss.close(() => r()); }),
  };
}

const OPENED: ProjectOpened = {
  commit: "0123456789abcdef0123+dirty",
  projectId: "p-1",
  name: "Carport",
  modelVersion: "mv",
  elements: 42,
  unresolvedRefs: [],
  cached: false,
  discovered: { layers: 1, evidence: 2, results: 0, refused: [] },
};

describe("native app client", () => {
  test("opens a project and returns what the app found beside the model", async () => {
    const app = await fakeApp("0.13", (m) => (m.cmd === "project.open" ? { ok: true, result: OPENED } : null));
    try {
      const s = await NativeSession.connect(app.port);
      const r = asProjectOpened(await s.call("project.open", { repo: "C:\\work\\carport" }));
      s.close();
      assert.deepEqual(r.discovered, OPENED.discovered);
      assert.equal(app.seen[0].cmd, "hello");
      assert.equal(app.seen[0].client, "lite-step-vscode");
      assert.deepEqual(app.seen[1].args, { repo: "C:\\work\\carport" });
      assert.equal(app.seen[1].source, "script");
      assert.equal(describeOpened(r), "Carport: 42 elements, 1 layer, 2 evidence scenes (built, commit 0123456789ab)");
    } finally {
      await app.close();
    }
  });

  test("a refusal carries the app's code, message and the field it names", async () => {
    const app = await fakeApp("0.14", () => ({
      ok: false,
      error: { code: "user_active", message: "the person is using the view", detail: { path: "args.runId" } },
    }));
    try {
      const s = await NativeSession.connect(app.port);
      await assert.rejects(s.call("sim.play", { runId: "r" }), (e: unknown) => {
        assert.ok(e instanceof NativeCommandError);
        assert.equal(e.code, "user_active");
        assert.match(e.message, /sim\.play: user_active: the person is using the view \(at args\.runId\)/);
        return true;
      });
      s.close();
    } finally {
      await app.close();
    }
  });

  test("an app older than the commands used here is refused by name", async () => {
    const app = await fakeApp("0.12", () => null);
    try {
      await assert.rejects(NativeSession.connect(app.port), (e: unknown) => {
        assert.ok(e instanceof NativeConnectionError);
        assert.match(e.message, /speaks native-control 0\.12.*needs 0\.13/);
        return true;
      });
      assert.equal(await probeNative(app.port), false);
    } finally {
      await app.close();
    }
  });

  test("a reply outside the contract is an error, never an empty result", async () => {
    const app = await fakeApp("0.13", () => ({ ok: true }));
    try {
      const s = await NativeSession.connect(app.port);
      await assert.rejects(s.call("layer.list"), /breaks the contract/);
      s.close();
    } finally {
      await app.close();
    }
  });

  test("a command the app never answers times out by name; a closed port is not the app", async () => {
    const app = await fakeApp("0.13", () => null);
    const port = app.port;
    try {
      const s = await NativeSession.connect(port);
      await assert.rejects(s.call("project.open", { repo: "x" }, 150), /project\.open: no reply from the native app/);
      s.close();
      assert.equal(await probeNative(port), true);
    } finally {
      await app.close();
    }
    assert.equal(await probeNative(port, 500), false);
  });

  test("a result that lacks what the command promises is refused, not shown half-filled", () => {
    assert.throws(() => asProjectOpened({}), /project\.open: the native app's reply breaks the contract/);
    assert.throws(() => asProjectOpened({ ...OPENED, discovered: { layers: 1 } }), /discovered must be/);
    assert.throws(() => asProjectOpened({ ...OPENED, elements: "42" }), /missing or mistyped/);
    assert.equal(asProjectOpened({ ...OPENED }).elements, 42);
    assert.throws(() => asEvidenceOpened({ points: 1 }), /evidence\.open/);
    assert.throws(() => asEvidenceList({ scenes: [{ id: "a" }], refused: [] }), /evidence\.list/);
    assert.throws(() => asSimResults({ results: [] }), /sim\.results/);
    assert.deepEqual(asSimResults({ results: [], refused: [] }).results, []);
  });

  test("a peer that sends JSON null is not the app, and a null reply is ignored", async () => {
    const { WebSocketServer } = await import("ws");
    const wss = new WebSocketServer({ host: "127.0.0.1", port: 0 });
    await new Promise<void>((r) => wss.once("listening", () => r()));
    wss.on("connection", (ws) => ws.send("null"));
    try {
      await assert.rejects(NativeSession.connect((wss.address() as { port: number }).port), /not a JSON object/);
    } finally {
      for (const c of wss.clients) c.terminate();
      await new Promise<void>((r) => wss.close(() => r()));
    }
  });

  test("protocol versions: same major, minor at least 13, nothing malformed", () => {
    assert.equal(nativeProtocolOk("0.13"), true);
    assert.equal(nativeProtocolOk("0.20"), true);
    for (const bad of ["0.12", "1.0", "0.13.1", "v0.13", "", 0.13, null]) {
      assert.equal(nativeProtocolOk(bad), false, String(bad));
    }
  });

  test("the start command names the builder's Python, this lite-step and Godot", () => {
    const s = nativeStartCommand({
      nativePath: "C:\\src\\ginnung-native\\",
      python: "C:\\py\\python.exe",
      port: 8765,
      liteStepPath: "C:\\src\\lite-step",
      godotPath: "C:\\godot\\godot.exe",
    });
    assert.equal(s.command, "C:\\py\\python.exe");
    assert.deepEqual(s.args, ["-m", "ginnung_native", "run", "--port", "8765", "--detach", "--json"]);
    assert.deepEqual(s.env, {
      PYTHONPATH: "C:\\src\\ginnung-native\\tools",
      GINNUNG_BUILDER_PYTHON: "C:\\py\\python.exe",
      LITE_STEP_PATH: "C:\\src\\lite-step",
      GODOT_BIN: "C:\\godot\\godot.exe",
    });
    assert.deepEqual(nativeStartCommand({ nativePath: "/src/gn", python: "python3", port: 1 }).env, {
      PYTHONPATH: "/src/gn/tools",
      GINNUNG_BUILDER_PYTHON: "python3",
    });
  });
});

describe("the Datum chosen with `lite-step datum setup`", () => {
  test("a source, an installed Datum and no Datum read back", () => {
    assert.deepEqual(parseDatumChoice('{"kind":"source","path":"C:/src/datum-source","godot":"C:/g.exe"}', "f"),
      { kind: "source", path: "C:/src/datum-source", godot: "C:/g.exe" });
    assert.deepEqual(parseDatumChoice('{"kind":"headless","path":"/d"}', "f"), { kind: "headless", path: "/d" });
    assert.deepEqual(parseDatumChoice('{"kind":"none"}', "f"), { kind: "none" });
  });

  test("a wrong file is refused by name, as the command line refuses it", () => {
    for (const bad of ['{"kind":"cloud","path":"x"}', '{"kind":"source"}', '{"kind":"app","path":"x","godot":"g"}',
      '{"kind":"none","path":"x"}', '{"kind":"source","path":"x","extra":1}', '["source"]', "not json"]) {
      assert.throws(() => parseDatumChoice(bad, "C:/home/.ginnung/datum.json"), /datum\.json/, bad);
    }
  });
});

// ── native-control 0.34: who is connecting (the local ticket) ──

import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { NativeRefusedError, chooseProof, forgetResumes, localSecret } from "../src/native-client";

const NONCE = "n".repeat(24);
const DEVICE = "datum_device_00000001";
const API = "https://api.example.test";
const TICKET = "lt_" + "K".repeat(43);
const RESUME = "R".repeat(43);

/**
 * A 0.34 app: greets with auth and account, answers hello through `onHello` (a result, or a close reason for
 * 4403), counts connections.
 */
async function fakeApp034(opts: { signedIn: boolean; secretFile?: string | null; onHello: (msg: any, n: number) => object | string }) {
  const seen: any[] = [];
  let n = 0;
  const wss = new WebSocketServer({ host: "127.0.0.1", port: 0 });
  await new Promise<void>((r) => wss.once("listening", () => r()));
  wss.on("connection", (ws) => {
    const conn = ++n;
    ws.send(JSON.stringify({
      event: "hello", protocol: "0.34", mode: "render",
      auth: { required: false, nonce: NONCE, device: opts.signedIn ? DEVICE : null, secretFile: opts.secretFile ?? null },
      account: opts.signedIn ? { signedIn: true, api: API } : { signedIn: false },
    }));
    ws.on("message", (data) => {
      const msg = JSON.parse(data.toString());
      seen.push(msg);
      if (msg.cmd !== "hello") return;
      const r = opts.onHello(msg, conn);
      if (typeof r === "string") ws.close(4403, r);
      else ws.send(JSON.stringify({ id: msg.id, ok: true, result: { protocol: "0.34", ...r } }));
    });
  });
  return {
    port: (wss.address() as { port: number }).port,
    seen,
    connections: () => n,
    close: () => new Promise<void>((r) => { for (const c of wss.clients) c.terminate(); wss.close(() => r()); }),
  };
}

function secretDir(): { dir: string; file: (port: number, secret: string) => string } {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "datum-secret-"));
  return {
    dir,
    file: (port, secret) => {
      const f = path.join(dir, `control-${port}.json`);
      fs.writeFileSync(f, JSON.stringify({ port, secret, pid: 1 }));
      return f;
    },
  };
}

describe("who is connecting (native-control 0.34)", () => {
  test("a signed-in Datum gets a ticket for its device and nonce, then the resume secret", async () => {
    forgetResumes();
    const asked: string[][] = [];
    const app = await fakeApp034({
      signedIn: true,
      onHello: (m) => m.ticket === TICKET || m.resume === RESUME
        ? { verified: { by: m.ticket ? "ginnung" : "resume", device: { kind: "vscode", name: "WS-7" }, resume: m.ticket ? RESUME : null } }
        : "ticket:unknown",
    });
    try {
      const proof = { ticket: async (api: string, device: string, nonce: string) => { asked.push([api, device, nonce]); return TICKET; } };
      const s = await NativeSession.connect(app.port, 5000, proof);
      s.close();
      assert.deepEqual(asked, [[API, DEVICE, NONCE]], "one ticket, for the API, device and nonce the hello named");
      assert.equal(app.seen[0].ticket, TICKET);
      assert.deepEqual(s.verified, { by: "ginnung", device: { kind: "vscode", name: "WS-7" }, resume: RESUME });
      const again = await NativeSession.connect(app.port, 5000, proof);
      again.close();
      assert.equal(asked.length, 1, "the next connection uses the resume secret, not a new ticket");
      assert.equal(app.seen[1].resume, RESUME);
      assert.equal(again.verified?.by, "resume");
    } finally {
      await app.close();
    }
  });

  test("no ticket to be had: the local secret file, read only from Datum's folder", async () => {
    forgetResumes();
    const sd = secretDir();
    const app0 = await fakeApp034({ signedIn: true, onHello: () => ({}) });
    const port = app0.port;
    await app0.close();
    const secret = "S".repeat(43);
    const file = sd.file(port, secret);
    const app = await fakeApp034({
      signedIn: true, secretFile: file,
      onHello: (m) => (m.secret === secret ? { verified: { by: "os-user", device: null, resume: null } } : "secret"),
    });
    try {
      const lines: string[] = [];
      const s = await NativeSession.connect(app.port, 5000, {
        ticket: async () => { throw new Error("not signed in to https://api.example.test"); },
        secretDir: sd.dir, log: (l) => lines.push(l),
      });
      s.close();
      assert.equal(app.seen[0].secret, secret);
      assert.equal(app.seen[0].ticket, undefined);
      assert.deepEqual(s.verified, { by: "os-user", device: null, resume: null });
      assert.ok(lines.some((l) => l.includes("not signed in")), "why there was no ticket is logged");
      // Never a file outside the folder, or not named control-<port>.json.
      const outside = path.join(os.tmpdir(), `control-${port}.json`);
      fs.writeFileSync(outside, JSON.stringify({ secret }));
      assert.equal(localSecret({ auth: { secretFile: outside } }, sd.dir), null);
      const other = path.join(sd.dir, "other.json");
      fs.writeFileSync(other, JSON.stringify({ secret }));
      assert.equal(localSecret({ auth: { secretFile: other } }, sd.dir), null);
      fs.writeFileSync(path.join(sd.dir, "control-1.json"), "{not json");
      assert.equal(localSecret({ auth: { secretFile: path.join(sd.dir, "control-1.json") } }, sd.dir), null);
      assert.equal(localSecret({ auth: { secretFile: file } }, sd.dir), secret);
      fs.rmSync(outside);
    } finally {
      await app.close();
      fs.rmSync(sd.dir, { recursive: true, force: true });
    }
  });

  test("a refusal is named; a stale resume is forgotten and the connection made again", async () => {
    forgetResumes();
    const other = await fakeApp034({ signedIn: true, onHello: () => "ticket:other_user" });
    try {
      await assert.rejects(NativeSession.connect(other.port, 5000, { ticket: async () => TICKET }), (e: unknown) => {
        assert.ok(e instanceof NativeRefusedError);
        assert.equal(e.reason, "ticket:other_user");
        assert.match(e.message, /another Ginnung account/);
        return true;
      });
      assert.equal(await probeNative(other.port), true, "an app that refuses is still there");
    } finally {
      await other.close();
    }
    let tickets = 0;
    const app = await fakeApp034({
      signedIn: true,
      onHello: (m, n) => n === 2 && m.resume ? "resume"
        : { verified: { by: m.ticket ? "ginnung" : "resume", device: { kind: "vscode", name: "WS-7" }, resume: m.ticket ? RESUME : null } },
    });
    try {
      const proof = { ticket: async () => { tickets++; return TICKET; } };
      (await NativeSession.connect(app.port, 5000, proof)).close();
      const s = await NativeSession.connect(app.port, 5000, proof); // connection 2 refuses the resume (Datum restarted)
      s.close();
      assert.equal(app.connections(), 3);
      assert.equal(tickets, 2, "a new ticket after the refused resume");
      assert.equal(s.verified?.by, "ginnung");
    } finally {
      await app.close();
    }
  });

  test("an app before 0.34 gets nothing; a signed-out one gets no ticket", async () => {
    forgetResumes();
    let asked = 0;
    const proof = { ticket: async () => { asked++; return TICKET; }, secretDir: os.tmpdir() };
    assert.deepEqual(await chooseProof(1, { event: "hello", protocol: "0.33" }, proof), {});
    assert.deepEqual(await chooseProof(1, { auth: { nonce: NONCE, device: null, secretFile: null }, account: { signedIn: false } }, proof), {});
    assert.equal(asked, 0);
    const old = await fakeApp("0.33", () => null);
    try {
      const s = await NativeSession.connect(old.port, 5000, proof);
      s.close();
      assert.deepEqual(Object.keys(old.seen[0]).sort(), ["client", "cmd", "id", "source"]);
      assert.equal(s.verified, null);
    } finally {
      await old.close();
    }
  });
});
