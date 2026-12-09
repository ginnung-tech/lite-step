/**
 * This computer's Ginnung sign-in, held by `lite-step auth` (contract device-auth): one device token per
 * computer in the OS keychain, shared by the terminal, VS Code and Blender. Every consumer here asks
 * lite-step for it instead of holding a token of its own:
 *
 *  - the extension (Git link and clone, the issue nudge);
 *  - `git-credential-ginnung`, run by Git;
 *  - the BCF MCP server, run by an agent.
 *
 * How lite-step is run: `GINNUNG_AUTH_PYTHON` / `GINNUNG_LITE_STEP` when set, else `~/.ginnung/lite-step.json`
 * (`{python, liteStepPath}`), which `lite-step auth login` writes. Not a secret: it names a program the
 * same OS user already runs.
 *
 * The token travels on lite-step's stdout into this process only. It is never logged, never written to a
 * file, and never put in an error message.
 *
 * No `vscode` import: Git's helper and the MCP server are plain Node.
 */

import type { ComputerAccount, VerifyAnswer } from "./bridge-proof";
import { execFile, spawn, type ChildProcess } from "child_process";
import * as fs from "fs";
import * as os from "os";
import * as path from "path";

export interface AuthRunner {
  python: string;
  liteStepPath: string;
}

export interface SignedInToken {
  api: string;
  token: string;
  expiresAt: string | null;
}

/** Not signed in (exit 3), or Ginnung refused the token and this computer is now signed out (exit 4). */
export class NotSignedIn extends Error {
  constructor(message: string, readonly refused: boolean) {
    super(message);
    this.name = "NotSignedIn";
  }
}

export type ExecImpl = (
  file: string,
  args: string[],
  opts: { cwd: string; env: NodeJS.ProcessEnv; input?: string; timeoutMs: number }
) => Promise<{ code: number; stdout: string; stderr: string }>;

const CONTROL_CHARS_RE = /[\u0000-\u001f\u007f]/;

export function runnerFilePath(configDir?: string): string {
  return path.join(configDir ?? process.env.GINNUNG_CONFIG_DIR ?? path.join(os.homedir(), ".ginnung"), "lite-step.json");
}

/** True when `dir` is a lite-step checkout with the auth tool. */
export function hasAuthTool(dir: string): boolean {
  return fs.existsSync(path.join(dir, "tools", "auth", "cli.py")) && fs.existsSync(path.join(dir, "lite_step"));
}

function validRunner(python: unknown, liteStepPath: unknown): AuthRunner | null {
  if (typeof python !== "string" || typeof liteStepPath !== "string") return null;
  const p = python.trim();
  const l = liteStepPath.trim();
  if (!p || !l || CONTROL_CHARS_RE.test(p) || CONTROL_CHARS_RE.test(l)) return null;
  return hasAuthTool(l) ? { python: p, liteStepPath: l } : null;
}

/** How to run `lite-step auth` outside VS Code: the environment, else the file login wrote; null when neither. */
export function resolveRunner(env: NodeJS.ProcessEnv = process.env, configDir?: string): AuthRunner | null {
  if (env.GINNUNG_AUTH_PYTHON || env.GINNUNG_LITE_STEP) {
    return validRunner(env.GINNUNG_AUTH_PYTHON || "python", env.GINNUNG_LITE_STEP);
  }
  try {
    const doc = JSON.parse(fs.readFileSync(runnerFilePath(configDir), "utf-8")) as Record<string, unknown>;
    return validRunner(doc.python, doc.liteStepPath);
  } catch {
    return null;
  }
}

/** A runner from the extension's own settings (`litestep.pythonPath`, the lite-step checkout it found). */
export function runnerFor(python: string, liteStepPath: string): AuthRunner | null {
  return validRunner(python || "python", liteStepPath);
}

const realExec: ExecImpl = (file, args, opts) =>
  new Promise((resolve) => {
    const child = execFile(
      file,
      args,
      { cwd: opts.cwd, env: opts.env, timeout: opts.timeoutMs, windowsHide: true, maxBuffer: 1024 * 1024, encoding: "utf-8" },
      (err, stdout, stderr) => {
        const code = err ? (typeof (err as { code?: unknown }).code === "number" ? (err as { code: number }).code : 1) : 0;
        resolve({ code, stdout: String(stdout), stderr: String(stderr) });
      }
    );
    if (opts.input !== undefined) child.stdin?.end(opts.input);
  });

function runEnv(runner: AuthRunner, base: NodeJS.ProcessEnv = process.env): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { ...base, PYTHONPATH: runner.liteStepPath, PYTHONIOENCODING: "utf-8" };
  delete env.ELECTRON_RUN_AS_NODE; // VS Code's own flag must not leak into Python's children
  return env;
}

/**
 * `lite-step auth <command>`, run as the tool's own script (`tools/auth/cli.py`), not `python -m lite_step auth`:
 * the package import pulls in the compiler's numerical stack (scipy, ortools, pandas, numba), about 1.2 s on
 * every call, where the tool itself starts in 0.15 s. Git's helper, the MCP server and Datum's hello all wait on it.
 */
function authArgs(runner: AuthRunner, command: string, api?: string, extra: string[] = []): string[] {
  return [path.join(runner.liteStepPath, "tools", "auth", "cli.py"), command, ...(api ? ["--api", api] : []), ...extra];
}

/** The last line of lite-step's stderr, without its "error: " prefix: safe to show (never holds the token). */
function said(stderr: string, fallback: string): string {
  const line = stderr.trim().split(/\r?\n/).filter(Boolean).pop() ?? "";
  return line.replace(/^error:\s*/, "") || fallback;
}

/**
 * The signed-in token for `api` (default: the API last signed in to), renewed by lite-step when a day old.
 * Throws NotSignedIn when there is none or Ginnung refused it; Error when lite-step could not be run.
 */
export async function signedInToken(runner: AuthRunner, api?: string, exec: ExecImpl = realExec): Promise<SignedInToken> {
  const r = await exec(runner.python, authArgs(runner, "token", api), { cwd: runner.liteStepPath, env: runEnv(runner), timeoutMs: 60_000 });
  if (r.code === 3) throw new NotSignedIn(said(r.stderr, "not signed in: run `lite-step auth login`"), false);
  if (r.code === 4) throw new NotSignedIn(said(r.stderr, "Ginnung refused this computer's sign-in"), true);
  if (r.code !== 0) throw new Error(`lite-step auth could not be run (${runner.python}): ${said(r.stderr, `exit ${r.code}`)}`);
  let doc: Record<string, unknown>;
  try {
    doc = JSON.parse(r.stdout) as Record<string, unknown>;
  } catch {
    throw new Error("lite-step auth token answered something that is not JSON");
  }
  if (typeof doc.token !== "string" || !doc.token || typeof doc.api !== "string" || !doc.api) {
    throw new Error("lite-step auth token answered without a token or an API");
  }
  return { api: doc.api, token: doc.token, expiresAt: typeof doc.expiresAt === "string" ? doc.expiresAt : null };
}

/**
 * A local ticket (device-auth 0.2) for the program listening as `audienceDevice` (Ginnung Datum's hello names it
 * and its `nonce`), from this computer's sign-in to `api`. lite-step answers exit 3 when this computer is not
 * signed in to `api`, so the device token only ever goes to an API it signed in to, whatever a listener names.
 */
export async function localTicket(runner: AuthRunner, api: string, audienceDevice: string, nonce: string,
  exec: ExecImpl = realExec, timeoutMs = 3500): Promise<string> {
  // `--name=value`: a nonce or device id may begin with "-", which argparse would read as a flag.
  const r = await exec(runner.python,
    authArgs(runner, "ticket", api, [`--audience=${audienceDevice}`, `--nonce=${nonce}`]),
    { cwd: runner.liteStepPath, env: runEnv(runner), timeoutMs });
  if (r.code === 3) throw new NotSignedIn(said(r.stderr, `not signed in to ${api}`), false);
  if (r.code === 4) throw new NotSignedIn(said(r.stderr, "Ginnung refused this computer's sign-in"), true);
  if (r.code !== 0) throw new Error(said(r.stderr, `lite-step auth ticket failed (exit ${r.code})`));
  let doc: Record<string, unknown>;
  try {
    doc = JSON.parse(r.stdout) as Record<string, unknown>;
  } catch {
    throw new Error("lite-step auth ticket answered something that is not JSON");
  }
  if (typeof doc.ticket !== "string" || !/^lt_[A-Za-z0-9_-]{43}$/.test(doc.ticket)) {
    throw new Error("lite-step auth ticket answered without a ticket");
  }
  return doc.ticket;
}

/**
 * `lite-step auth verify`: whether a ticket a local program brought to VS Code's bridge belongs to this computer's
 * account and device, for the nonce VS Code handed out (local-bridge 2.0). Throws NotSignedIn when this computer is
 * not signed in to `api` (or Ginnung refused its sign-in), Error when it could not be checked.
 */
export async function verifyTicket(runner: AuthRunner, api: string, ticket: string, nonce: string,
  exec: ExecImpl = realExec, timeoutMs = 5000): Promise<VerifyAnswer> {
  const r = await exec(runner.python, authArgs(runner, "verify", api, [`--ticket=${ticket}`, `--nonce=${nonce}`]),
    { cwd: runner.liteStepPath, env: runEnv(runner), timeoutMs });
  if (r.code === 3) throw new NotSignedIn(said(r.stderr, `not signed in to ${api}`), false);
  if (r.code === 4) throw new NotSignedIn(said(r.stderr, "Ginnung refused this computer's sign-in"), true);
  if (r.code !== 0) throw new Error(said(r.stderr, `lite-step auth verify failed (exit ${r.code})`));
  let doc: Record<string, unknown>;
  try {
    doc = JSON.parse(r.stdout) as Record<string, unknown>;
  } catch {
    throw new Error("lite-step auth verify answered something that is not JSON");
  }
  const d = doc.device as Record<string, unknown> | undefined;
  if (doc.sameUser === true && d && typeof d.kind === "string" && typeof d.name === "string") {
    return { sameUser: true, device: { kind: d.kind, name: d.name } };
  }
  if (doc.sameUser === false && typeof doc.reason === "string") return { sameUser: false, reason: doc.reason };
  throw new Error("lite-step auth verify answered neither shape of device-auth 0.2");
}

/** `lite-step auth status --json`: whether this computer is signed in, to which API, and its device id. */
export async function computerAccount(runner: AuthRunner, api?: string, exec: ExecImpl = realExec): Promise<ComputerAccount> {
  const r = await exec(runner.python, authArgs(runner, "status", api, ["--json"]),
    { cwd: runner.liteStepPath, env: runEnv(runner), timeoutMs: 10_000 });
  if (r.code !== 0) throw new Error(said(r.stderr, `lite-step auth status failed (exit ${r.code})`));
  let doc: Record<string, unknown>;
  try {
    doc = JSON.parse(r.stdout) as Record<string, unknown>;
  } catch {
    throw new Error("lite-step auth status answered something that is not JSON");
  }
  if (typeof doc.signedIn !== "boolean") throw new Error("lite-step auth status answered without signedIn");
  return {
    signedIn: doc.signedIn,
    ...(typeof doc.api === "string" ? { api: doc.api } : {}),
    ...(typeof doc.deviceId === "string" ? { deviceId: doc.deviceId } : {}),
  };
}

/** Ginnung answered 401 to `token`: let lite-step forget it when it is this computer's sign-in. Never throws. */
export async function reportRefused(runner: AuthRunner, api: string, token: string, exec: ExecImpl = realExec): Promise<boolean> {
  try {
    const r = await exec(runner.python, authArgs(runner, "refused", api), {
      cwd: runner.liteStepPath,
      env: runEnv(runner),
      input: token,
      timeoutMs: 20_000,
    });
    return r.code === 0 && /"forgotten":\s*true/.test(r.stdout);
  } catch {
    return false;
  }
}

export interface SignOutResult {
  wasSignedIn: boolean;
  warning?: string;
}

export async function signOut(runner: AuthRunner, api?: string, exec: ExecImpl = realExec): Promise<SignOutResult> {
  const r = await exec(runner.python, authArgs(runner, "logout", api), { cwd: runner.liteStepPath, env: runEnv(runner), timeoutMs: 30_000 });
  if (r.code !== 0) throw new Error(said(r.stderr, `lite-step auth logout failed (exit ${r.code})`));
  const warning = r.stderr.split(/\r?\n/).find((l) => l.startsWith("warning: "));
  return { wasSignedIn: /^Signed out/m.test(r.stdout), warning: warning?.slice("warning: ".length) };
}

export interface SignInEvents {
  /** The code to confirm and the page to confirm it on. */
  onCode(userCode: string, verificationUri: string): void;
}

export interface SignedIn {
  api: string;
  email: string;
  deviceName: string;
  expiresAt: string;
}

export interface SignInHandle {
  done: Promise<SignedIn>;
  cancel(): void;
}

export type SpawnImpl = (file: string, args: string[], opts: { cwd: string; env: NodeJS.ProcessEnv }) => ChildProcess;

const realSpawn: SpawnImpl = (file, args, opts) => spawn(file, args, { ...opts, windowsHide: true, stdio: ["ignore", "pipe", "pipe"] });

/**
 * Run the device sign-in as `kind` (the extension: "vscode"). lite-step does the flow and keeps the token;
 * this side shows the code and opens the page (`--no-browser`: VS Code opens it with openExternal).
 */
export function startSignIn(
  runner: AuthRunner,
  opts: { api?: string; kind: "vscode" | "cli" | "blender"; name?: string },
  events: SignInEvents,
  spawnImpl: SpawnImpl = realSpawn
): SignInHandle {
  const extra = ["--json", "--no-browser", "--kind", opts.kind, ...(opts.name ? ["--name", opts.name] : [])];
  const child = spawnImpl(runner.python, authArgs(runner, "login", opts.api, extra), { cwd: runner.liteStepPath, env: runEnv(runner) });
  let cancelled = false;
  const done = new Promise<SignedIn>((resolve, reject) => {
    let out = "";
    let err = "";
    let result: SignedIn | null = null;
    let failure: string | null = null;
    child.stdout?.setEncoding("utf-8");
    child.stderr?.setEncoding("utf-8");
    child.stdout?.on("data", (chunk: string) => {
      out += chunk;
      let nl: number;
      while ((nl = out.indexOf("\n")) >= 0) {
        const line = out.slice(0, nl).trim();
        out = out.slice(nl + 1);
        if (!line) continue;
        let ev: Record<string, unknown>;
        try {
          ev = JSON.parse(line) as Record<string, unknown>;
        } catch {
          continue;
        }
        if (ev.event === "code" && typeof ev.userCode === "string" && typeof ev.verificationUri === "string") {
          events.onCode(ev.userCode, ev.verificationUri);
        } else if (ev.event === "signed-in") {
          result = {
            api: String(ev.api ?? ""),
            email: String(ev.email ?? ""),
            deviceName: String(ev.deviceName ?? ""),
            expiresAt: String(ev.expiresAt ?? ""),
          };
        } else if (ev.event === "error") {
          failure = String(ev.message ?? "sign-in failed");
        }
      }
    });
    child.stderr?.on("data", (chunk: string) => {
      err += chunk;
    });
    child.on("error", (e) => reject(new Error(`lite-step auth could not be run (${runner.python}): ${e.message}`)));
    child.on("close", (code) => {
      if (result && code === 0) resolve(result);
      else if (cancelled) reject(new Error("Sign-in cancelled."));
      else reject(new Error(failure ?? said(err, `lite-step auth login ended with exit ${code}`)));
    });
  });
  return {
    done,
    cancel: () => {
      cancelled = true;
      child.kill();
    },
  };
}
