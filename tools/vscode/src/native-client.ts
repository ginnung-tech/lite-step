/**
 * Client for the Ginnung native app's control channel (contract `native-control`).
 *
 * The app shows a project: its model, its layers and evidence scenes, its kept
 * simulation results. This side only asks it to; nothing is computed here.
 *
 * One JSON object per WebSocket text message. The app speaks first (`hello`
 * event), the client answers with a `hello` command, then sends commands and
 * matches replies by id. No `vscode` import: the node tests run this file.
 */

import { WebSocket } from "ws";

/** `project.open` reports `discovered` and the layer, evidence and simulation commands exist from here on. */
export const NATIVE_PROTOCOL_MIN: readonly [number, number] = [0, 13];
export const NATIVE_CLIENT_NAME = "lite-step-vscode";
export const DEFAULT_NATIVE_PORT = 8765;

/** The app refused a command. `code` is from the contract's closed list. */
export class NativeCommandError extends Error {
  constructor(
    readonly cmd: string,
    readonly code: string,
    message: string,
    readonly detail: Record<string, unknown>
  ) {
    const at = typeof detail.path === "string" ? ` (at ${detail.path})` : "";
    super(`${cmd}: ${code}: ${message}${at}`);
  }
}

/** The app could not be reached, or what it sent is outside the contract. */
export class NativeConnectionError extends Error {}

export interface RefusedRecord {
  file: string;
  at: string;
  reason: string;
}

export interface Discovered {
  layers: number;
  evidence: number;
  results: number;
  refused: RefusedRecord[];
  note?: string;
}

export interface ProjectOpened {
  commit: string;
  projectId: string;
  name: string | null;
  modelVersion: string;
  elements: number;
  unresolvedRefs: string[];
  cached: boolean;
  discovered: Discovered;
}

export interface EvidenceScene {
  id: string;
  claim: { text: string };
  stale: boolean;
}

export interface SimResult {
  runId: string;
  title: string;
  level: string;
  solver: string;
  playableTo: number;
}

/** True when an app speaking `version` ("MAJOR.MINOR") has what this client uses. A malformed version is refused. */
export function nativeProtocolOk(version: unknown): boolean {
  if (typeof version !== "string") return false;
  const m = /^(0|[1-9]\d*)\.(0|[1-9]\d*)$/.exec(version);
  if (!m) return false;
  return Number(m[1]) === NATIVE_PROTOCOL_MIN[0] && Number(m[2]) >= NATIVE_PROTOCOL_MIN[1];
}

type Reply = { id?: string; ok?: boolean; result?: unknown; error?: { code?: unknown; message?: unknown; detail?: unknown } };

export class NativeSession {
  private next = 1;
  private readonly waiting = new Map<string, { cmd: string; resolve: (v: any) => void; reject: (e: Error) => void; timer: NodeJS.Timeout }>();

  private constructor(
    private readonly ws: WebSocket,
    /** The app's `hello` event. */
    readonly hello: Record<string, unknown>
  ) {
    ws.on("message", (data) => this.onMessage(data.toString()));
    ws.on("close", () => this.failAll(new NativeConnectionError("the native app closed the connection")));
    ws.on("error", (e) => this.failAll(new NativeConnectionError(`native app connection: ${e.message}`)));
  }

  /** Connects, waits for the app's hello, checks its protocol and answers it. */
  static connect(port: number, timeoutMs = 5000): Promise<NativeSession> {
    return new Promise((resolve, reject) => {
      const url = `ws://127.0.0.1:${port}`;
      const ws = new WebSocket(url);
      let done = false;
      const fail = (e: Error) => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        try { ws.terminate(); } catch { /* already gone */ }
        reject(e);
      };
      const timer = setTimeout(() => fail(new NativeConnectionError(`no hello from the native app on ${url} within ${timeoutMs} ms`)), timeoutMs);
      ws.once("error", (e) => fail(new NativeConnectionError(`could not reach the native app on ${url}: ${e.message}`)));
      ws.once("message", (data) => {
        const first = parseObject(data.toString());
        if (!first) {
          return fail(new NativeConnectionError(`${url} did not answer as the native app (not a JSON object)`));
        }
        if (first.event !== "hello") {
          return fail(new NativeConnectionError(`${url} did not answer as the native app (no hello)`));
        }
        if (!nativeProtocolOk(first.protocol)) {
          return fail(new NativeConnectionError(
            `the native app speaks native-control ${String(first.protocol)}; this extension needs ` +
            `${NATIVE_PROTOCOL_MIN[0]}.${NATIVE_PROTOCOL_MIN[1]} or later of ${NATIVE_PROTOCOL_MIN[0]}.x. Update the app.`));
        }
        done = true;
        clearTimeout(timer);
        ws.removeAllListeners("error");
        const session = new NativeSession(ws, first);
        session.send("hello", { client: NATIVE_CLIENT_NAME }, 5000).then(() => resolve(session), (e) => {
          session.close();
          reject(e);
        });
      });
    });
  }

  /** Runs one command and returns its `result`. Rejects with NativeCommandError when the app refuses. */
  call<T = Record<string, unknown>>(cmd: string, args: Record<string, unknown> = {}, timeoutMs = 30000): Promise<T> {
    return this.send(cmd, { args }, timeoutMs) as Promise<T>;
  }

  close(): void {
    try { this.ws.close(); } catch { /* already gone */ }
  }

  private send(cmd: string, body: Record<string, unknown>, timeoutMs: number): Promise<unknown> {
    return new Promise((resolve, reject) => {
      const id = `v-${this.next++}`;
      const timer = setTimeout(() => {
        this.waiting.delete(id);
        reject(new NativeConnectionError(`${cmd}: no reply from the native app within ${Math.round(timeoutMs / 1000)} s`));
      }, timeoutMs);
      this.waiting.set(id, { cmd, resolve, reject, timer });
      try {
        this.ws.send(JSON.stringify({ id, source: "script", cmd, ...body }));
      } catch (e: any) {
        clearTimeout(timer);
        this.waiting.delete(id);
        reject(new NativeConnectionError(`${cmd}: could not send to the native app: ${e.message}`));
      }
    });
  }

  private onMessage(text: string): void {
    const msg = parseObject(text) as Reply | null;
    if (!msg) return; // not ours to interpret; a reply that never comes times out by name
    if (typeof msg.id !== "string") return; // an event
    const w = this.waiting.get(msg.id);
    if (!w) return;
    this.waiting.delete(msg.id);
    clearTimeout(w.timer);
    if (msg.ok === true && isObject(msg.result)) {
      return w.resolve(msg.result);
    }
    const e = msg.error;
    if (msg.ok === false && e && typeof e.code === "string" && typeof e.message === "string") {
      const detail = isObject(e.detail) ? e.detail : {};
      return w.reject(new NativeCommandError(w.cmd, e.code, e.message, detail));
    }
    w.reject(new NativeConnectionError(`${w.cmd}: the native app's reply breaks the contract: ${text.slice(0, 300)}`));
  }

  private failAll(e: Error): void {
    for (const [id, w] of this.waiting) {
      clearTimeout(w.timer);
      w.reject(e);
      this.waiting.delete(id);
    }
  }
}

function isObject(v: unknown): v is Record<string, unknown> {
  return v !== null && typeof v === "object" && !Array.isArray(v);
}

/** The JSON object in `text`, or null when it is not one (`null`, a list and a number are not). */
function parseObject(text: string): Record<string, unknown> | null {
  try {
    const v: unknown = JSON.parse(text);
    return isObject(v) ? v : null;
  } catch {
    return null;
  }
}

function broken(cmd: string, what: string): NativeConnectionError {
  return new NativeConnectionError(`${cmd}: the native app's reply breaks the contract: ${what}`);
}

function isRefused(v: unknown): v is RefusedRecord[] {
  return Array.isArray(v) && v.every((r) => isObject(r) && typeof r.file === "string" && typeof r.at === "string" && typeof r.reason === "string");
}

function isCount(v: unknown): v is number {
  return typeof v === "number" && Number.isInteger(v) && v >= 0;
}

function isStrings(v: unknown): v is string[] {
  return Array.isArray(v) && v.every((s) => typeof s === "string");
}

/** `project.open`'s result, checked: a reply that lacks a field is an error, never a half-filled message. */
export function asProjectOpened(r: Record<string, unknown>): ProjectOpened {
  const d = r.discovered;
  if (typeof r.commit !== "string" || typeof r.projectId !== "string" || !(r.name === null || typeof r.name === "string")
    || typeof r.modelVersion !== "string" || !isCount(r.elements) || !isStrings(r.unresolvedRefs) || typeof r.cached !== "boolean") {
    throw broken("project.open", "commit, projectId, name, modelVersion, elements, unresolvedRefs or cached is missing or mistyped");
  }
  if (!isObject(d) || !isCount(d.layers) || !isCount(d.evidence) || !isCount(d.results) || !isRefused(d.refused)
    || !(d.note === undefined || typeof d.note === "string")) {
    throw broken("project.open", "discovered must be {layers, evidence, results, refused}");
  }
  return r as unknown as ProjectOpened;
}

/** `evidence.list`'s result, checked. */
export function asEvidenceList(r: Record<string, unknown>): { scenes: EvidenceScene[]; refused: RefusedRecord[] } {
  const ok = Array.isArray(r.scenes) && r.scenes.every((s) => isObject(s) && typeof s.id === "string"
    && isObject(s.claim) && typeof s.claim.text === "string" && typeof s.stale === "boolean");
  if (!ok || !isRefused(r.refused)) throw broken("evidence.list", "scenes must be [{id, claim: {text}, stale}] with refused");
  return r as unknown as { scenes: EvidenceScene[]; refused: RefusedRecord[] };
}

export interface EvidenceOpened {
  points: number;
  measurements: number;
  frames: number;
  unresolvedRefs: string[];
}

/** `evidence.open`'s result, checked. */
export function asEvidenceOpened(r: Record<string, unknown>): EvidenceOpened {
  if (!isCount(r.points) || !isCount(r.measurements) || !isCount(r.frames) || !isStrings(r.unresolvedRefs)) {
    throw broken("evidence.open", "points, measurements, frames or unresolvedRefs is missing or mistyped");
  }
  return r as unknown as EvidenceOpened;
}

/** `sim.results`' result, checked. */
export function asSimResults(r: Record<string, unknown>): { results: SimResult[]; refused: RefusedRecord[] } {
  const ok = Array.isArray(r.results) && r.results.every((s) => isObject(s) && typeof s.runId === "string"
    && typeof s.title === "string" && typeof s.level === "string" && typeof s.solver === "string" && typeof s.playableTo === "number");
  if (!ok || !isRefused(r.refused)) throw broken("sim.results", "results must be [{runId, title, level, solver, playableTo}] with refused");
  return r as unknown as { results: SimResult[]; refused: RefusedRecord[] };
}

/** True when something that greets as the native app listens on `port`. */
export async function probeNative(port: number, timeoutMs = 1500): Promise<boolean> {
  try {
    (await NativeSession.connect(port, timeoutMs)).close();
    return true;
  } catch {
    return false;
  }
}

export interface NativeStart {
  command: string;
  args: string[];
  env: Record<string, string>;
}

/**
 * How to start the app from a `ginnung-native` checkout so that it can build
 * projects: `python -m ginnung_native run --port N --detach --json`, with the
 * builder's Python (it needs ifcopenshell), this lite-step and Godot named in
 * the environment. Pure: the caller spawns it.
 */
export function nativeStartCommand(o: {
  nativePath: string;
  python: string;
  port: number;
  liteStepPath?: string;
  godotPath?: string;
}): NativeStart {
  const sep = o.nativePath.includes("\\") ? "\\" : "/";
  let root = o.nativePath;
  while (root.endsWith("/") || root.endsWith("\\")) root = root.slice(0, -1);
  const env: Record<string, string> = {
    PYTHONPATH: `${root}${sep}tools`,
    GINNUNG_BUILDER_PYTHON: o.python,
  };
  if (o.liteStepPath) env.LITE_STEP_PATH = o.liteStepPath;
  if (o.godotPath) env.GODOT_BIN = o.godotPath;
  return {
    command: o.python,
    args: ["-m", "ginnung_native", "run", "--port", String(o.port), "--detach", "--json"],
    env,
  };
}

/** One line a person can read for what `project.open` returned. */
export function describeOpened(r: ProjectOpened): string {
  const d = r.discovered;
  const parts = [`${r.elements} elements`];
  const count = (n: number, one: string) => {
    if (n > 0) parts.push(n === 1 ? `1 ${one}` : `${n} ${one}s`);
  };
  count(d.layers, "layer");
  count(d.evidence, "evidence scene");
  count(d.results, "simulation result");
  const how = r.cached ? "cached" : "built";
  return `${r.name ?? r.projectId}: ${parts.join(", ")} (${how}, commit ${r.commit.slice(0, 12)})`;
}

/**
 * The Datum chosen with `lite-step datum setup`, kept in `~/.ginnung/datum.json`
 * (`$GINNUNG_CONFIG_DIR` moves the folder): the same choice the command line uses, so
 * a person sets Datum up once. Read strictly, as `tools/datum/locate.py` does:
 * an unknown kind or field is an error naming the file.
 */
export type DatumChoice =
  | { kind: "source"; path: string; godot?: string }
  | { kind: "app" | "headless"; path: string }
  | { kind: "none" };

export function parseDatumChoice(text: string, where: string): DatumChoice {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch (e: any) {
    throw new Error(`${where}: not readable JSON (${e?.message ?? e}); run \`lite-step datum setup\` again`);
  }
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) throw new Error(`${where}: expected an object`);
  const o = raw as Record<string, unknown>;
  const unknown = Object.keys(o).filter((k) => !["kind", "path", "godot"].includes(k));
  if (unknown.length) {
    const names = [...unknown].sort((x, y) => x.localeCompare(y));
    throw new Error(`${where}: unknown field(s) ${names.join(", ")}`);
  }
  const nonEmpty = (v: unknown) => typeof v === "string" && v.length > 0;
  if (o.kind === "none") {
    if (o.path !== undefined || o.godot !== undefined) throw new Error(`${where}: kind 'none' takes no path and no godot`);
    return { kind: "none" };
  }
  if (o.kind !== "source" && o.kind !== "app" && o.kind !== "headless") {
    throw new Error(`${where}: kind must be source, app, headless or none, got ${JSON.stringify(o.kind)}`);
  }
  if (!nonEmpty(o.path)) throw new Error(`${where}: path must be a non-empty string`);
  if (o.godot !== undefined && (!nonEmpty(o.godot) || o.kind !== "source")) {
    throw new Error(`${where}: godot is a non-empty string, and belongs to a source only`);
  }
  return o.kind === "source"
    ? { kind: "source", path: o.path as string, ...(o.godot !== undefined ? { godot: o.godot as string } : {}) }
    : { kind: o.kind, path: o.path as string };
}
