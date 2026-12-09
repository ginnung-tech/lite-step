/**
 * Who a local program is on the bridge (contract local-bridge 2.0, spec signed-in-everywhere step 7).
 *
 * A program on this computer (Ginnung Datum's `issue.submitted` nudge to VS Code; VS Code pushing a compile to
 * Blender) used to be accepted because it sent no `Origin`. Now it proves one of:
 *
 * - `ticket`: the same Ginnung account (a ticket naming the listener's device and the nonce in its hello, checked by
 *   the listener with `lite-step auth verify`);
 * - `secret`: the same OS user (the secret the listener wrote to a file only that user can read);
 * - `resume`: it brought a ticket within the last 10 minutes and was handed this.
 *
 * The listening half (`BridgeProofListener`) is VS Code's server on :9877; the client half (`chooseBridgeProof`) is
 * VS Code's push to Blender on :9876. Both mirror `tools/blender/local_proof.py`. No `vscode` import here.
 */
import { randomBytes, timingSafeEqual } from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

/** The close code for a refused proof (as native-control). */
export const REFUSED = 4403;
export const RESUME_MS = 10 * 60 * 1000;
export const VERIFY_TIMEOUT_MS = 5000;
/** How long this computer's sign-in, read for a hello, is reused. */
export const ACCOUNT_TTL_MS = 30_000;
const PROOFS = ["ticket", "secret", "resume"] as const;
const TICKET_RE = /^lt_[A-Za-z0-9_-]{43}$/;
const SECRET_RE = /^[A-Za-z0-9_-]{43}$/;
const DEVICE_ID_RE = /^[A-Za-z0-9_-]{16,64}$/;
const CLIENT_RE = /^[\x20-\x7e]{1,64}$/;

export interface BridgeVerified {
  by: "ginnung" | "os-user" | "resume" | "none";
  device: { kind: string; name: string } | null;
  resume: string | null;
}

/** `lite-step auth status --json` as far as the bridge reads it. */
export interface ComputerAccount {
  signedIn: boolean;
  api?: string;
  deviceId?: string;
}

/** device-auth 0.2's verify answer. */
export type VerifyAnswer =
  | { sameUser: true; device: { kind: string; name: string } }
  | { sameUser: false; reason: string };

/** A refused proof; `reason` is the close text. */
export class BridgeRefused extends Error {
  constructor(readonly reason: string) {
    super(reason);
  }
}

/** A ticket could not be checked (not signed in, no answer): not a judgement on the caller. */
export class Unverified extends Error {}

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

/** `~/.ginnung/<source>`; `GINNUNG_CONFIG_DIR` in place of `~/.ginnung` when set (as lite-step's tools). */
export function secretDir(source: string, env: NodeJS.ProcessEnv = process.env): string {
  return path.join(env.GINNUNG_CONFIG_DIR || path.join(os.homedir(), ".ginnung"), source);
}

function sameText(a: string, b: string): boolean {
  const x = Buffer.from(a);
  const y = Buffer.from(b);
  return x.length === y.length && timingSafeEqual(x, y);
}

function token(bytes: number): string {
  return randomBytes(bytes).toString("base64url");
}

export interface ListenerDeps {
  account: () => Promise<ComputerAccount>;
  verify: (api: string, ticket: string, nonce: string) => Promise<VerifyAnswer>;
  dir?: string;
  now?: () => number;
  log?: (line: string) => void;
}

/** The listening side: the secret file, the hello's `auth` and `account`, and checking a client's proof. */
export class BridgeProofListener {
  readonly dir: string;
  secretPath: string | null = null;
  private _secret = "";
  private readonly _resumes = new Map<string, { until: number; device: BridgeVerified["device"] }>();
  private readonly _now: () => number;
  private readonly _log: (line: string) => void;
  private _accountRead: { at: number; account: ComputerAccount } | null = null;

  constructor(readonly source: string, private readonly _deps: ListenerDeps) {
    this.dir = _deps.dir ?? secretDir(source);
    this._now = _deps.now ?? Date.now;
    this._log = _deps.log ?? ((line) => console.log(`[Lite-STEP] ${line}`));
  }

  /** Write a new secret for this listen. null (and `required: false`) when it cannot be written. */
  open(port: number): string | null {
    this._secret = token(32);
    const file = path.join(this.dir, `bridge-${port}.json`);
    try {
      fs.mkdirSync(this.dir, { recursive: true });
      const tmp = `${file}.${process.pid}.tmp`;
      fs.writeFileSync(tmp, JSON.stringify({ port, secret: this._secret, pid: process.pid }), { mode: 0o600 });
      fs.renameSync(tmp, file);
    } catch (e) {
      // Only the error code, never the error's text: nothing near the secret is logged.
      const code = (e as NodeJS.ErrnoException)?.code ?? "error";
      this._log(`could not write the local secret file ${file} (${code}); local programs are let in without proof`);
      this._secret = "";
      this.secretPath = null;
      return null;
    }
    this.secretPath = file;
    return file;
  }

  close(): void {
    if (this.secretPath) {
      try {
        fs.unlinkSync(this.secretPath);
      } catch {
        // already gone
      }
    }
    this.secretPath = null;
    this._secret = "";
    this._resumes.clear();
    this._accountRead = null;
  }

  get required(): boolean {
    return this.secretPath !== null;
  }

  /** A new nonce and the fields a local connection's hello gains. */
  async helloFields(): Promise<{ nonce: string; api: string | null; fields: Record<string, unknown> }> {
    const nonce = token(24);
    let acct: ComputerAccount = { signedIn: false };
    const now = this._now();
    if (this._accountRead && now - this._accountRead.at < ACCOUNT_TTL_MS) {
      acct = this._accountRead.account;
    } else {
      try {
        acct = await this._deps.account();
      } catch (e) {
        this._log(`this computer's Ginnung sign-in could not be read (${e instanceof Error ? e.message : e}); ` +
          "local programs prove themselves with the local secret");
      }
      this._accountRead = { at: now, account: acct };
    }
    const device = acct.signedIn === true && typeof acct.api === "string" && typeof acct.deviceId === "string"
      && DEVICE_ID_RE.test(acct.deviceId) ? acct.deviceId : null;
    const api = device ? (acct.api as string) : null;
    return {
      nonce,
      api,
      fields: {
        auth: { required: this.required, nonce, device, secretFile: this.secretPath },
        account: api ? { signedIn: true, api } : { signedIn: false },
      },
    };
  }

  static isProofFrame(frame: unknown): frame is Record<string, unknown> {
    return isObject(frame) && frame.type === "status" && frame.status === "connected";
  }

  /** The client's `status: "connected"` → verified; throws BridgeRefused. */
  async check(frame: unknown, nonce: string, api: string | null): Promise<BridgeVerified> {
    const none: BridgeVerified = { by: "none", device: null, resume: null };
    if (!BridgeProofListener.isProofFrame(frame)) {
      if (this.required) throw new BridgeRefused("required");
      return none;
    }
    const given = PROOFS.filter((k) => k in frame);
    if (given.length !== 1) {
      if (given.length === 0 && !this.required) return none;
      throw new BridgeRefused("required");
    }
    const kind = given[0];
    const value = frame[kind];
    if (typeof value !== "string") throw new BridgeRefused(kind === "ticket" ? "ticket:unknown" : kind);
    if (kind === "secret") {
      if (!this._secret || !sameText(value, this._secret)) throw new BridgeRefused("secret");
      return { by: "os-user", device: null, resume: null };
    }
    if (kind === "resume") {
      const now = this._now();
      for (const [s, r] of this._resumes) {
        if (r.until <= now) this._resumes.delete(s);
      }
      for (const [s, r] of this._resumes) {
        if (sameText(value, s)) return { by: "resume", device: r.device, resume: null };
      }
      throw new BridgeRefused("resume");
    }
    if (!TICKET_RE.test(value)) throw new BridgeRefused("ticket:unknown");
    if (!api) throw new BridgeRefused("ticket:unverified");
    let answer: VerifyAnswer;
    try {
      answer = await withTimeout(this._deps.verify(api, value, nonce), VERIFY_TIMEOUT_MS);
    } catch (e) {
      this._log(`a local program's Ginnung ticket could not be checked (${e instanceof Error ? e.message : e}); ` +
        "it may use the local secret");
      throw new BridgeRefused("ticket:unverified");
    }
    if (answer.sameUser !== true) throw new BridgeRefused(`ticket:${answer.reason || "unknown"}`);
    const device = { kind: answer.device.kind, name: answer.device.name };
    const resume = token(32);
    this._resumes.set(resume, { until: this._now() + RESUME_MS, device });
    return { by: "ginnung", device, resume };
  }
}

function withTimeout<T>(p: Promise<T>, ms: number): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const t = setTimeout(() => reject(new Unverified(`no answer in ${ms} ms`)), ms);
    p.then((v) => { clearTimeout(t); resolve(v); }, (e) => { clearTimeout(t); reject(e); });
  });
}

/** For the log and the status bar: "VS Code on WS-7", "Ginnung Datum (same OS user)". */
export function whoIs(verified: BridgeVerified, client: unknown): string {
  const labels: Record<string, string> = {
    vscode: "VS Code", blender: "Blender", cli: "the terminal",
    "native-desktop": "Ginnung Datum", "native-ios": "Ginnung Datum", "native-android": "Ginnung Datum", "native-quest": "Ginnung Datum",
  };
  if (verified.device) return `${labels[verified.device.kind] ?? verified.device.kind} on ${verified.device.name}`;
  const name = typeof client === "string" && CLIENT_RE.test(client) ? client : "a local program";
  return `${name} (${verified.by === "os-user" ? "same OS user" : "unverified"})`;
}

// — the client's half ———————————————————————————————————————————————————————

/**
 * The secret in the file a hello names: only from where `source` keeps it, only a file named bridge-<port>.json,
 * so whatever listens on the port cannot make this client read another file. null when none.
 */
export function bridgeSecret(hello: unknown, source: string, dir = secretDir(source)): string | null {
  const auth = isObject(hello) ? hello.auth : undefined;
  const file = isObject(auth) ? auth.secretFile : undefined;
  if (typeof file !== "string" || !/^bridge-\d{1,5}\.json$/.test(path.basename(file))) return null;
  const fold = (p: string) => (process.platform === "win32" ? path.resolve(p).toLowerCase() : path.resolve(p));
  if (fold(path.dirname(file)) !== fold(dir)) return null;
  try {
    const doc: unknown = JSON.parse(fs.readFileSync(file, "utf-8"));
    const secret = isObject(doc) ? doc.secret : undefined;
    return typeof secret === "string" && SECRET_RE.test(secret) ? secret : null;
  } catch {
    return null;
  }
}

export interface ClientProof {
  /** A ticket for `api`, the listener's device and nonce (lite-step auth ticket). Throws when there is none. */
  ticket?: (api: string, audienceDevice: string, nonce: string) => Promise<string>;
  dir?: string;
  log?: (line: string) => void;
}

const RESUME_KEEP_MS = 9 * 60 * 1000; // the listener keeps one 10 minutes
const kept = new Map<string, { secret: string; until: number }>();

/** Forget the resume secrets (tests). */
export function forgetBridgeResumes(): void {
  kept.clear();
}

/** Keep the resume a `verified` handed out, for the next connection to this port. */
export function keepBridgeResume(source: string, port: number, verified: BridgeVerified, now = Date.now()): void {
  if (verified.resume) kept.set(`${source}:${port}`, { secret: verified.resume, until: now + RESUME_KEEP_MS });
}

export function dropBridgeResume(source: string, port: number): void {
  kept.delete(`${source}:${port}`);
}

/**
 * What to put in `status: "connected"`: a kept resume, a ticket when both sides are signed in to the same API, the
 * secret, or nothing (a 1.x tool asks for none).
 */
export async function chooseBridgeProof(source: string, port: number, hello: unknown, proof: ClientProof,
  opts: { skipTicket?: boolean; now?: number } = {}): Promise<Record<string, string>> {
  const auth = isObject(hello) ? hello.auth : undefined;
  if (!isObject(auth) || typeof auth.nonce !== "string") return {};
  const k = kept.get(`${source}:${port}`);
  if (k && k.until > (opts.now ?? Date.now()) && !opts.skipTicket) return { resume: k.secret };
  const account = isObject(hello) ? hello.account : undefined;
  if (!opts.skipTicket && proof.ticket && isObject(account) && account.signedIn === true
    && typeof account.api === "string" && typeof auth.device === "string") {
    try {
      return { ticket: await proof.ticket(account.api, auth.device, auth.nonce) };
    } catch (e) {
      proof.log?.(`no Ginnung ticket for ${source} (${e instanceof Error ? e.message : e}); using the local secret`);
    }
  }
  const secret = bridgeSecret(hello, source, proof.dir ?? secretDir(source));
  return secret ? { secret } : {};
}

export function asBridgeVerified(v: unknown): BridgeVerified | null {
  if (!isObject(v) || !["ginnung", "os-user", "resume", "none"].includes(v.by as string)) return null;
  const d = v.device;
  const device = isObject(d) && typeof d.kind === "string" && typeof d.name === "string" ? { kind: d.kind, name: d.name } : null;
  return { by: v.by as BridgeVerified["by"], device, resume: typeof v.resume === "string" ? v.resume : null };
}
