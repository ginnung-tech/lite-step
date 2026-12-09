// local-bridge 2.0: a local program proves who it is. The listener's checks, VS Code's real server on a free port,
// and VS Code's push to a Blender that asks for proof.
import { afterEach, beforeEach, describe, test } from "node:test";
import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { AddressInfo } from "node:net";
import { WebSocket, WebSocketServer } from "ws";
import {
  BridgeProofListener,
  BridgeRefused,
  type ComputerAccount,
  type VerifyAnswer,
  bridgeSecret,
  chooseBridgeProof,
  forgetBridgeResumes,
} from "../src/bridge-proof";
import { LiteStepServer, type ServerHost } from "../src/server";
import { pushIfcToBlender } from "../src/blender-client";

const API = "https://api.example.test";
const DEVICE = "computer_device_0001";
const TICKET = "lt_" + "Q".repeat(43);

class Fake {
  signedIn = false;
  answer: VerifyAnswer = { sameUser: true, device: { kind: "native-desktop", name: "WS-7" } };
  unverified = false;
  hang = false;
  calls: Array<[string, string, string]> = [];
  accountReads = 0;
  now = 1_000_000;
  account = async (): Promise<ComputerAccount> => {
    this.accountReads++;
    return { signedIn: this.signedIn, api: API, deviceId: DEVICE };
  };
  verify = (api: string, ticket: string, nonce: string): Promise<VerifyAnswer> => {
    this.calls.push([api, ticket, nonce]);
    if (this.hang) return new Promise(() => {});
    if (this.unverified) return Promise.reject(new Error("no answer from Ginnung"));
    return Promise.resolve(this.answer);
  };
}

let dir: string;
let fake: Fake;
let listener: BridgeProofListener;

beforeEach(() => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), "bridge-proof-"));
  fake = new Fake();
  listener = new BridgeProofListener("vscode", { account: fake.account, verify: fake.verify, dir, now: () => fake.now, log: () => {} });
  forgetBridgeResumes();
});

afterEach(() => {
  listener.close();
  fs.rmSync(dir, { recursive: true, force: true });
});

const refusedWith = (reason: string) => (e: unknown) => e instanceof BridgeRefused && e.reason === reason;

describe("the listener's checks", () => {
  test("the secret file: written per listen, 43 characters, removed on close; the hello names it", async () => {
    const file = listener.open(9877)!;
    assert.equal(file, path.join(dir, "bridge-9877.json"));
    const doc = JSON.parse(fs.readFileSync(file, "utf-8"));
    assert.equal(doc.port, 9877);
    assert.match(doc.secret, /^[A-Za-z0-9_-]{43}$/);
    const { fields } = await listener.helloFields();
    assert.deepEqual(fields.auth, { required: true, nonce: (fields.auth as { nonce: string }).nonce, device: null, secretFile: file });
    assert.deepEqual(fields.account, { signedIn: false });
    listener.close();
    assert.equal(fs.existsSync(file), false);
  });

  test("signed in: the hello names the device and API; the account is read once per 30 s", async () => {
    listener.open(9877);
    fake.signedIn = true;
    const a = await listener.helloFields();
    const b = await listener.helloFields();
    assert.equal((a.fields.auth as { device: string }).device, DEVICE);
    assert.deepEqual(a.fields.account, { signedIn: true, api: API });
    assert.notEqual(a.nonce, b.nonce);
    assert.equal(fake.accountReads, 1);
    fake.now += 30_001;
    await listener.helloFields();
    assert.equal(fake.accountReads, 2);
  });

  test("each wrong, missing or doubled proof is refused with its reason", async () => {
    listener.open(9877);
    const nonce = "n".repeat(24);
    const frame = (p: Record<string, unknown>) => ({ type: "status", status: "connected", ...p });
    await assert.rejects(listener.check({ type: "ifc.push" }, nonce, API), refusedWith("required"));
    await assert.rejects(listener.check(frame({}), nonce, API), refusedWith("required"));
    await assert.rejects(listener.check(frame({ ticket: TICKET, secret: "x" }), nonce, API), refusedWith("required"));
    await assert.rejects(listener.check(frame({ secret: "x".repeat(43) }), nonce, API), refusedWith("secret"));
    await assert.rejects(listener.check(frame({ resume: "r".repeat(43) }), nonce, API), refusedWith("resume"));
    await assert.rejects(listener.check(frame({ ticket: "lt_short" }), nonce, API), refusedWith("ticket:unknown"));
    await assert.rejects(listener.check(frame({ ticket: TICKET }), nonce, null), refusedWith("ticket:unverified"));
    assert.equal(fake.calls.length, 0, "nothing malformed reaches Ginnung");
  });

  test("a ticket is checked with the nonce and API; the resume it hands out lasts 10 minutes", async () => {
    listener.open(9877);
    const frame = (p: Record<string, unknown>) => ({ type: "status", status: "connected", ...p });
    const v = await listener.check(frame({ ticket: TICKET }), "n".repeat(24), API);
    assert.deepEqual(fake.calls, [[API, TICKET, "n".repeat(24)]]);
    assert.equal(v.by, "ginnung");
    assert.deepEqual(v.device, { kind: "native-desktop", name: "WS-7" });
    fake.now += 599_000;
    assert.deepEqual(await listener.check(frame({ resume: v.resume }), "m".repeat(24), API),
      { by: "resume", device: { kind: "native-desktop", name: "WS-7" }, resume: null });
    fake.now += 2_000;
    await assert.rejects(listener.check(frame({ resume: v.resume }), "m".repeat(24), API), refusedWith("resume"));
    for (const reason of ["unknown", "other_user", "other_device", "nonce_mismatch"]) {
      fake.answer = { sameUser: false, reason };
      await assert.rejects(listener.check(frame({ ticket: TICKET }), "n".repeat(24), API), refusedWith(`ticket:${reason}`));
    }
    fake.unverified = true;
    await assert.rejects(listener.check(frame({ ticket: TICKET }), "n".repeat(24), API), refusedWith("ticket:unverified"));
  });

  test("without a secret file nothing is required, and a frame with no proof is let in unverified", async () => {
    const blocked = path.join(dir, "a-file");
    fs.writeFileSync(blocked, "");
    const l = new BridgeProofListener("vscode", { account: fake.account, verify: fake.verify, dir: blocked, log: () => {} });
    assert.equal(l.open(9877), null);
    assert.equal(l.required, false);
    assert.deepEqual(await l.check({ type: "issue.submitted" }, "n".repeat(24), null), { by: "none", device: null, resume: null });
  });

  test("a client reads the secret only from where the source keeps it, and only bridge-<port>.json", () => {
    fs.writeFileSync(path.join(dir, "bridge-9876.json"), JSON.stringify({ secret: "s".repeat(43) }));
    const elsewhere = fs.mkdtempSync(path.join(os.tmpdir(), "elsewhere-"));
    fs.writeFileSync(path.join(elsewhere, "bridge-9876.json"), JSON.stringify({ secret: "e".repeat(43) }));
    fs.writeFileSync(path.join(dir, "other.json"), JSON.stringify({ secret: "o".repeat(43) }));
    const hello = (file: string) => ({ auth: { nonce: "n".repeat(24), device: null, secretFile: file } });
    assert.equal(bridgeSecret(hello(path.join(dir, "bridge-9876.json")), "blender", dir), "s".repeat(43));
    assert.equal(bridgeSecret(hello(path.join(elsewhere, "bridge-9876.json")), "blender", dir), null);
    assert.equal(bridgeSecret(hello(path.join(dir, "other.json")), "blender", dir), null);
    fs.rmSync(elsewhere, { recursive: true, force: true });
  });

  test("a client picks a ticket when both sides are signed in, else the secret; a 1.x hello asks nothing", async () => {
    fs.writeFileSync(path.join(dir, "bridge-9876.json"), JSON.stringify({ secret: "s".repeat(43) }));
    const auth = { nonce: "n".repeat(24), device: DEVICE, secretFile: path.join(dir, "bridge-9876.json") };
    const asked: string[] = [];
    const proof = { dir, ticket: async (api: string, device: string, nonce: string) => { asked.push(`${api} ${device} ${nonce}`); return TICKET; } };
    assert.deepEqual(await chooseBridgeProof("blender", 9876, { auth, account: { signedIn: true, api: API } }, proof), { ticket: TICKET });
    assert.deepEqual(asked, [`${API} ${DEVICE} ${"n".repeat(24)}`]);
    assert.deepEqual(await chooseBridgeProof("blender", 9876, { auth, account: { signedIn: false } }, proof), { secret: "s".repeat(43) });
    const noTicket = { dir, ticket: async () => { throw new Error("not signed in to " + API); } };
    assert.deepEqual(await chooseBridgeProof("blender", 9876, { auth, account: { signedIn: true, api: API } }, noTicket), { secret: "s".repeat(43) });
    assert.deepEqual(await chooseBridgeProof("blender", 9876, { type: "hello", version: "1.4" }, proof), {});
  });
});

// ── VS Code's server ────────────────────────────────────────────────────────────

function freePort(): Promise<number> {
  return new Promise((resolve) => {
    const s = new WebSocketServer({ host: "127.0.0.1", port: 0 }, () => {
      const p = (s.address() as AddressInfo).port;
      s.close(() => resolve(p));
    });
  });
}

interface Conn { ws: WebSocket; frames: Array<Record<string, unknown>>; closed: Promise<[number, string]> }

function open(port: number): Promise<Conn> {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(`ws://127.0.0.1:${port}`);
    const frames: Array<Record<string, unknown>> = [];
    const closed = new Promise<[number, string]>((r) => ws.on("close", (code, reason) => r([code, reason.toString()])));
    ws.on("message", (d) => {
      frames.push(JSON.parse(d.toString()));
      if (frames.length === 1) resolve({ ws, frames, closed });
    });
    ws.on("error", reject);
  });
}

const until = async (cond: () => boolean, ms = 3000) => {
  const end = Date.now() + ms;
  while (!cond()) {
    if (Date.now() > end) throw new Error("timed out");
    await new Promise((r) => setTimeout(r, 10));
  }
};

const ISSUE = { type: "issue.submitted", project: "P0003", topic: "11111111-1111-4111-8111-111111111111",
  bcfBaseUrl: "https://api.ginnung.tech/bcf/2.1", title: "Carport east" };

describe("VS Code's server, a local program", () => {
  let server: LiteStepServer;
  let port: number;
  let issues: unknown[];

  beforeEach(async () => {
    port = await freePort();
    issues = [];
    const host: ServerHost = { allowedOrigins: () => [], warn: () => {}, error: () => {}, showStatus: () => {}, localProof: listener };
    server = new LiteStepServer(host, port);
    server.onIssueSubmitted = (i) => issues.push(i);
    server.start();
    await until(() => fs.existsSync(path.join(dir, `bridge-${port}.json`)));
    await new Promise((r) => setTimeout(r, 50));
  });

  afterEach(() => server.stop());

  test("the hello asks for proof; a nudge with none is closed 4403 required and never reaches the user", async () => {
    const c = await open(port);
    assert.equal(c.frames[0].version, "2.0");
    assert.equal((c.frames[0].auth as { required: boolean }).required, true);
    c.ws.send(JSON.stringify(ISSUE));
    assert.deepEqual(await c.closed, [4403, "required"]);
    assert.deepEqual(issues, []);
  });

  test("with the local secret the nudge is delivered", async () => {
    const c = await open(port);
    const secret = JSON.parse(fs.readFileSync(path.join(dir, `bridge-${port}.json`), "utf-8")).secret;
    c.ws.send(JSON.stringify({ type: "status", status: "connected", client: "ginnung-datum", secret }));
    await until(() => c.frames.length === 2);
    assert.deepEqual(c.frames[1], { type: "status", status: "verified", verified: { by: "os-user", device: null, resume: null } });
    c.ws.send(JSON.stringify(ISSUE));
    await until(() => issues.length === 1);
    c.ws.close();
  });

  test("with a ticket Ginnung accepts: verified as the device, with a resume", async () => {
    fake.signedIn = true;
    const c = await open(port);
    const auth = c.frames[0].auth as { nonce: string; device: string };
    assert.equal(auth.device, DEVICE);
    c.ws.send(JSON.stringify({ type: "status", status: "connected", client: "ginnung-datum", ticket: TICKET }));
    await until(() => c.frames.length === 2);
    assert.deepEqual(fake.calls, [[API, TICKET, auth.nonce]]);
    const v = c.frames[1].verified as { by: string; resume: string };
    assert.equal(v.by, "ginnung");
    assert.match(v.resume, /^[A-Za-z0-9_-]{43}$/);
    c.ws.send(JSON.stringify(ISSUE));
    await until(() => issues.length === 1);
    c.ws.close();
  });

  test("a ticket another account brought is closed with the reason; one that cannot be checked says unverified", async () => {
    fake.signedIn = true;
    fake.answer = { sameUser: false, reason: "other_user" };
    const a = await open(port);
    a.ws.send(JSON.stringify({ type: "status", status: "connected", ticket: TICKET }));
    assert.deepEqual(await a.closed, [4403, "ticket:other_user"]);
    fake.unverified = true;
    const b = await open(port);
    b.ws.send(JSON.stringify({ type: "status", status: "connected", ticket: TICKET }));
    assert.deepEqual(await b.closed, [4403, "ticket:unverified"]);
  });

  test("a frame sent while the ticket is being checked closes the connection", async () => {
    fake.signedIn = true;
    fake.hang = true;
    const c = await open(port);
    c.ws.send(JSON.stringify({ type: "status", status: "connected", ticket: TICKET }));
    c.ws.send(JSON.stringify(ISSUE));
    assert.deepEqual(await c.closed, [4403, "required"]);
    assert.deepEqual(issues, []);
  });

  test("a web page's hello is unchanged", async () => {
    const page = await new Promise<Record<string, unknown>>((resolve, reject) => {
      const ws = new WebSocket(`ws://127.0.0.1:${port}`, { headers: { Origin: "https://ginnung.tech" } });
      ws.on("message", (d) => { resolve(JSON.parse(d.toString())); ws.close(); });
      ws.on("error", reject);
    });
    assert.equal(page.auth, undefined);
    assert.equal(page.account, undefined);
    assert.notEqual(page.version, "2.0");
  });
});

// ── VS Code's push to Blender ───────────────────────────────────────────────────

/** A Blender that speaks local-bridge 2.0 with a listener of its own. */
async function fakeBlender(blender: BridgeProofListener): Promise<{ port: number; loaded: string[]; closeAll: () => Promise<void> }> {
  const port = await freePort();
  blender.open(port);
  const loaded: string[] = [];
  const wss = new WebSocketServer({ host: "127.0.0.1", port });
  wss.on("connection", (ws) => {
    let nonce = "";
    let api: string | null = null;
    let ready = false;
    let header: Record<string, unknown> | null = null;
    void blender.helloFields().then((h) => {
      nonce = h.nonce;
      api = h.api;
      ws.send(JSON.stringify({ type: "hello", version: "2.0", source: "blender", ...h.fields }));
    });
    ws.on("message", (data, isBinary) => {
      if (!ready) {
        blender.check(JSON.parse(data.toString()), nonce, api).then((v) => {
          ready = true;
          ws.send(JSON.stringify({ type: "status", status: "verified", verified: v }));
        }, (e) => ws.close(4403, (e as BridgeRefused).reason));
        return;
      }
      if (!isBinary) {
        header = JSON.parse(data.toString());
        return;
      }
      loaded.push(String(header?.filename));
      ws.send(JSON.stringify({ type: "status", id: header?.id, status: "loaded" }));
    });
  });
  await new Promise<void>((r) => wss.once("listening", () => r()));
  return { port, loaded, closeAll: () => new Promise((r) => { for (const c of wss.clients) c.terminate(); wss.close(() => r()); }) };
}

describe("VS Code's push to Blender", () => {
  let blenderDir: string;
  let blender: BridgeProofListener;
  let bfake: Fake;

  beforeEach(() => {
    blenderDir = fs.mkdtempSync(path.join(os.tmpdir(), "blender-"));
    bfake = new Fake();
    blender = new BridgeProofListener("blender", { account: bfake.account, verify: bfake.verify, dir: blenderDir, now: () => bfake.now, log: () => {} });
  });

  afterEach(() => {
    blender.close();
    fs.rmSync(blenderDir, { recursive: true, force: true });
  });

  test("signed in: a ticket, then the resume it was handed; Ginnung is asked once", async () => {
    bfake.signedIn = true;
    const b = await fakeBlender(blender);
    try {
      const asked: string[] = [];
      const proof = { dir: blenderDir, ticket: async (_api: string, device: string) => { asked.push(device); return TICKET; } };
      const first = await pushIfcToBlender(Buffer.from("ISO-10303-21;"), "a.ifc", b.port, 3000, undefined, undefined, proof);
      const second = await pushIfcToBlender(Buffer.from("ISO-10303-21;"), "b.ifc", b.port, 3000, undefined, undefined, proof);
      assert.equal(first.success, true, first.message);
      assert.equal(second.success, true, second.message);
      assert.deepEqual(b.loaded, ["a.ifc", "b.ifc"]);
      assert.deepEqual(asked, [DEVICE]);
      assert.equal(bfake.calls.length, 1);
    } finally {
      await b.closeAll();
    }
  });

  test("a ticket Blender cannot check is retried with the secret; a refused resume is dropped and retried", async () => {
    bfake.signedIn = true;
    bfake.unverified = true;
    const b = await fakeBlender(blender);
    try {
      const proof = { dir: blenderDir, ticket: async () => TICKET };
      const r = await pushIfcToBlender(Buffer.from("x"), "c.ifc", b.port, 3000, undefined, undefined, proof);
      assert.equal(r.success, true, r.message);
      assert.deepEqual(b.loaded, ["c.ifc"]);
      bfake.unverified = false;
      assert.equal((await pushIfcToBlender(Buffer.from("x"), "d.ifc", b.port, 3000, undefined, undefined, proof)).success, true);
      blender.close();                // Blender restarted: its resumes are gone, a new secret is written
      blender.open(b.port);
      const again = await pushIfcToBlender(Buffer.from("x"), "e.ifc", b.port, 3000, undefined, undefined, proof);
      assert.equal(again.success, true, again.message);
      assert.deepEqual(b.loaded, ["c.ifc", "d.ifc", "e.ifc"]);
    } finally {
      await b.closeAll();
    }
  });

  test("another account's ticket is refused and said so; nothing loads", async () => {
    bfake.signedIn = true;
    bfake.answer = { sameUser: false, reason: "other_user" };
    const b = await fakeBlender(blender);
    try {
      const r = await pushIfcToBlender(Buffer.from("x"), "f.ifc", b.port, 3000, undefined, undefined, { dir: blenderDir, ticket: async () => TICKET });
      assert.equal(r.success, false);
      assert.match(r.message, /another Ginnung account/);
      assert.deepEqual(b.loaded, []);
    } finally {
      await b.closeAll();
    }
  });
});
