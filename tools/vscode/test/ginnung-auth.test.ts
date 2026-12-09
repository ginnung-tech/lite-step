// This computer's sign-in as the extension, Git's helper and the MCP server reach it: through
// `lite-step auth`, never holding a token of their own (contract device-auth).
import { describe, test } from "node:test";
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { PassThrough } from "node:stream";
import type { ChildProcess } from "node:child_process";
import {
  type AuthRunner,
  type ExecImpl,
  NotSignedIn,
  type SpawnImpl,
  computerAccount,
  localTicket,
  reportRefused,
  verifyTicket,
  resolveRunner,
  runnerFor,
  signOut,
  signedInToken,
  startSignIn,
} from "../src/ginnung-auth";

const SECRET = "eyJhbGciOiJIUzI1NiJ9.device-token-never-logged.sig";

function checkout(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "lite-step-"));
  fs.mkdirSync(path.join(dir, "lite_step"));
  fs.mkdirSync(path.join(dir, "tools", "auth"), { recursive: true });
  fs.writeFileSync(path.join(dir, "tools", "auth", "cli.py"), "");
  return dir;
}

function fakeExec(answer: { code: number; stdout?: string; stderr?: string }) {
  const calls: Array<{ file: string; args: string[]; cwd: string; env: NodeJS.ProcessEnv; input?: string }> = [];
  const exec: ExecImpl = async (file, args, opts) => {
    calls.push({ file, args, cwd: opts.cwd, env: opts.env, input: opts.input });
    return { code: answer.code, stdout: answer.stdout ?? "", stderr: answer.stderr ?? "" };
  };
  return { exec, calls };
}

describe("lite-step auth from Node", () => {
  const runner: AuthRunner = { python: "py", liteStepPath: "/ls" };

  test("a local ticket: asked for the listener's API, device and nonce; refusals say which", async () => {
    const ticket = "lt_" + "K".repeat(43);
    const f = fakeExec({ code: 0, stdout: JSON.stringify({ api: "https://api.example.test", ticket, expiresAt: "2026-12-09T00:01:00Z" }) });
    assert.equal(await localTicket(runner, "https://api.example.test", "datum_device_00000001", "n".repeat(24), f.exec), ticket);
    assert.deepEqual(f.calls[0].args, [path.join(runner.liteStepPath, "tools", "auth", "cli.py"), "ticket", "--api", "https://api.example.test",
      "--audience=datum_device_00000001", "--nonce=" + "n".repeat(24)]);
    await assert.rejects(localTicket(runner, "https://x", "d", "n", fakeExec({ code: 3, stderr: "error: not signed in to https://x\n" }).exec),
      (e: unknown) => e instanceof NotSignedIn && !e.refused && /not signed in to https:\/\/x/.test(e.message));
    await assert.rejects(localTicket(runner, "https://x", "d", "n", fakeExec({ code: 4, stderr: "error: Signed out by Ginnung.\n" }).exec),
      (e: unknown) => e instanceof NotSignedIn && e.refused);
    await assert.rejects(localTicket(runner, "https://x", "d", "n", fakeExec({ code: 0, stdout: '{"ticket": "lt_short"}' }).exec), /without a ticket/);
    await assert.rejects(localTicket(runner, "https://x", "d", "n", fakeExec({ code: 1, stderr: "error: the nonce is not one\n" }).exec), /the nonce is not one/);
  });

  test("a ticket check (local-bridge 2.0): dashed values as --name=value, the two answers, the exits", async () => {
    const ticket = "lt_" + "-".repeat(43);
    const nonce = "-" + "n".repeat(23);
    const ok = fakeExec({ code: 0, stdout: JSON.stringify({ api: "https://x", sameUser: true, device: { kind: "native-desktop", name: "WS" } }) });
    assert.deepEqual(await verifyTicket(runner, "https://x", ticket, nonce, ok.exec), { sameUser: true, device: { kind: "native-desktop", name: "WS" } });
    assert.deepEqual(ok.calls[0].args, [path.join(runner.liteStepPath, "tools", "auth", "cli.py"), "verify", "--api", "https://x",
      `--ticket=${ticket}`, `--nonce=${nonce}`]);
    const no = fakeExec({ code: 0, stdout: JSON.stringify({ api: "https://x", sameUser: false, reason: "other_user" }) });
    assert.deepEqual(await verifyTicket(runner, "https://x", ticket, nonce, no.exec), { sameUser: false, reason: "other_user" });
    await assert.rejects(verifyTicket(runner, "https://x", ticket, nonce, fakeExec({ code: 3 }).exec), (e: unknown) => e instanceof NotSignedIn && !e.refused);
    await assert.rejects(verifyTicket(runner, "https://x", ticket, nonce, fakeExec({ code: 4 }).exec), (e: unknown) => e instanceof NotSignedIn && e.refused);
    await assert.rejects(verifyTicket(runner, "https://x", ticket, nonce, fakeExec({ code: 0, stdout: '{"sameUser": true}' }).exec), /neither shape/);
  });

  test("this computer's account: signed in or not, its API and device id, nothing else", async () => {
    const f = fakeExec({ code: 0, stdout: JSON.stringify({ api: "https://x", signedIn: true, deviceId: "d".repeat(24), email: "p@example.com" }) });
    assert.deepEqual(await computerAccount(runner, undefined, f.exec), { signedIn: true, api: "https://x", deviceId: "d".repeat(24) });
    assert.deepEqual(f.calls[0].args.slice(1), ["status", "--json"]);
    await assert.rejects(computerAccount(runner, undefined, fakeExec({ code: 0, stdout: "{}" }).exec), /without signedIn/);
  });

  test("the token: asked for one API, run in the checkout with its PYTHONPATH and without VS Code's Node flag", async () => {
    const saved = process.env.ELECTRON_RUN_AS_NODE;
    process.env.ELECTRON_RUN_AS_NODE = "1";
    try {
      const f = fakeExec({ code: 0, stdout: JSON.stringify({ api: "https://api.ginnung.tech", token: SECRET, expiresAt: "2027-01-07T00:00:00Z" }) });
      const got = await signedInToken(runner, "https://api.ginnung.tech", f.exec);
      assert.deepEqual(got, { api: "https://api.ginnung.tech", token: SECRET, expiresAt: "2027-01-07T00:00:00Z" });
      assert.deepEqual(f.calls[0].args, [path.join(runner.liteStepPath, "tools", "auth", "cli.py"), "token", "--api", "https://api.ginnung.tech"]);
      assert.equal(f.calls[0].cwd, "/ls");
      assert.equal(f.calls[0].env.PYTHONPATH, "/ls");
      assert.equal(f.calls[0].env.ELECTRON_RUN_AS_NODE, undefined);
    } finally {
      if (saved === undefined) delete process.env.ELECTRON_RUN_AS_NODE;
      else process.env.ELECTRON_RUN_AS_NODE = saved;
    }
  });

  test("exit 3 is not signed in, exit 4 is refused; anything else is a failure to run, never 'not signed in'", async () => {
    await assert.rejects(signedInToken(runner, undefined, fakeExec({ code: 3, stderr: "error: not signed in to x: run `lite-step auth login`\n" }).exec),
      (e: unknown) => e instanceof NotSignedIn && !e.refused && /lite-step auth login/.test(e.message));
    await assert.rejects(signedInToken(runner, undefined, fakeExec({ code: 4, stderr: "error: Signed out by Ginnung. Run `lite-step auth login`.\n" }).exec),
      (e: unknown) => e instanceof NotSignedIn && e.refused);
    await assert.rejects(signedInToken(runner, undefined, fakeExec({ code: 1, stderr: "No module named lite_step\n" }).exec),
      (e: unknown) => !(e instanceof NotSignedIn) && /could not be run.*No module named lite_step/.test((e as Error).message));
    await assert.rejects(signedInToken(runner, undefined, fakeExec({ code: 0, stdout: "not json" }).exec), /not JSON/);
    await assert.rejects(signedInToken(runner, undefined, fakeExec({ code: 0, stdout: '{"api": "x"}' }).exec), /without a token/);
  });

  test("a refused token goes to lite-step on stdin, never in an argument", async () => {
    const f = fakeExec({ code: 0, stdout: '{"forgotten": true}' });
    assert.equal(await reportRefused(runner, "https://api.ginnung.tech", SECRET, f.exec), true);
    assert.equal(f.calls[0].input, SECRET);
    assert.ok(!f.calls[0].args.join(" ").includes(SECRET));
    assert.equal(await reportRefused(runner, "https://api.ginnung.tech", SECRET, fakeExec({ code: 0, stdout: '{"forgotten": false}' }).exec), false);
  });

  test("sign out reports whether this computer was signed in and passes on lite-step's warning", async () => {
    const out = await signOut(runner, undefined, fakeExec({ code: 0, stdout: "Signed out of https://api.ginnung.tech.\n", stderr: "warning: Ginnung could not be told\n" }).exec);
    assert.deepEqual(out, { wasSignedIn: true, warning: "Ginnung could not be told" });
    assert.equal((await signOut(runner, undefined, fakeExec({ code: 0, stdout: "Not signed in to x.\n" }).exec)).wasSignedIn, false);
  });

  test("which lite-step: the environment, else the file login wrote; a folder without the auth tool is never used", () => {
    const good = checkout();
    const cfg = fs.mkdtempSync(path.join(os.tmpdir(), "ginnung-cfg-"));
    assert.equal(resolveRunner({}, cfg), null);
    fs.writeFileSync(path.join(cfg, "lite-step.json"), JSON.stringify({ python: "/usr/bin/python3", liteStepPath: good }));
    assert.deepEqual(resolveRunner({}, cfg), { python: "/usr/bin/python3", liteStepPath: good });
    assert.deepEqual(resolveRunner({ GINNUNG_LITE_STEP: good }, cfg), { python: "python", liteStepPath: good });
    assert.equal(resolveRunner({ GINNUNG_LITE_STEP: os.tmpdir() }, cfg), null, "a folder that is not a lite-step checkout");
    fs.writeFileSync(path.join(cfg, "lite-step.json"), JSON.stringify({ python: "py\nevil", liteStepPath: good }));
    assert.equal(resolveRunner({}, cfg), null);
    fs.writeFileSync(path.join(cfg, "lite-step.json"), "{broken");
    assert.equal(resolveRunner({}, cfg), null);
    assert.equal(runnerFor("python", os.tmpdir()), null);
    assert.deepEqual(runnerFor("", good), { python: "python", liteStepPath: good });
  });
});

describe("signing in from VS Code", () => {
  const runner: AuthRunner = { python: "py", liteStepPath: "/ls" };

  function fakeChild() {
    const child = new EventEmitter() as ChildProcess & EventEmitter;
    const stdout = new PassThrough();
    const stderr = new PassThrough();
    Object.assign(child, { stdout, stderr, killed: false, kill: () => { (child as { killed: boolean }).killed = true; child.emit("close", null); return true; } });
    return { child, stdout, stderr };
  }

  test("the code is shown as it arrives, the sign-in resolves with who and which computer, and it runs as kind vscode", async () => {
    const { child, stdout } = fakeChild();
    let args: string[] = [];
    const spawnImpl: SpawnImpl = (_file, a) => { args = a; return child; };
    const codes: Array<[string, string]> = [];
    const h = startSignIn(runner, { api: "https://api.ginnung.tech", kind: "vscode" }, { onCode: (c, u) => codes.push([c, u]) }, spawnImpl);
    stdout.write('{"event": "code", "userCode": "WXYZ-2345", ');
    stdout.write('"verificationUri": "https://x/device?user_code=WXYZ-2345"}\n');
    await new Promise((r) => setImmediate(r));
    assert.deepEqual(codes, [["WXYZ-2345", "https://x/device?user_code=WXYZ-2345"]]);
    stdout.write('{"event": "signed-in", "api": "https://api.ginnung.tech", "email": "a@example.com", "deviceName": "WS-7", "expiresAt": "2027-01-07T00:00:00Z", "store": "Windows Credential Manager"}\n');
    stdout.end();
    child.emit("close", 0);
    assert.deepEqual(await h.done, { api: "https://api.ginnung.tech", email: "a@example.com", deviceName: "WS-7", expiresAt: "2027-01-07T00:00:00Z" });
    assert.deepEqual(args, [path.join(runner.liteStepPath, "tools", "auth", "cli.py"), "login", "--api", "https://api.ginnung.tech", "--json", "--no-browser", "--kind", "vscode"]);
  });

  test("a failure says lite-step's reason; cancelling stops lite-step and says cancelled", async () => {
    const a = fakeChild();
    const failed = startSignIn(runner, { kind: "vscode" }, { onCode: () => undefined }, () => a.child);
    a.stdout.write('{"event": "error", "message": "this environment has no device sign-in"}\n');
    a.stdout.end();
    a.child.emit("close", 1);
    await assert.rejects(failed.done, /no device sign-in/);

    const b = fakeChild();
    const cancelled = startSignIn(runner, { kind: "vscode" }, { onCode: () => undefined }, () => b.child);
    cancelled.cancel();
    await assert.rejects(cancelled.done, /cancelled/);
    assert.equal((b.child as unknown as { killed: boolean }).killed, true);
  });
});
