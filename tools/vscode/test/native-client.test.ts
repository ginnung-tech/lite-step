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
