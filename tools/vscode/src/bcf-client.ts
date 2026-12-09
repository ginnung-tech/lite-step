/**
 * A narrow BCF-API 2.1 client: the reads and the two writes the local agent's
 * tools need (a comment, and a topic status change), nothing else.
 *
 * Pure Node (no `vscode`), shared by the extension and
 * the stdio MCP server `bcf-mcp.ts`.
 *
 * The token never appears in an error, a log line or a result. Errors say what
 * went wrong and what to do, by kind.
 */

import { validateApiBaseUrl } from "./git-remote";

/** A BCF `project_id`. Ginnung's are `P0001`…; a third-party server's are often GUIDs. */
export const BCF_PROJECT_RE = /^[A-Za-z0-9][A-Za-z0-9._~-]{0,127}$/;
/** A BCF guid (topic, comment, viewpoint): a UUID. */
export const BCF_GUID_RE = /^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$/;

export const BCF_STATUSES = ["Open", "In Progress", "Resolved", "Closed"] as const;
export type BcfStatus = (typeof BCF_STATUSES)[number];

/** The label a topic carries when its submitter chose their own IDE agent (bcf-api, "Resolver label"). */
export const LOCAL_AGENT_LABEL = "Local agent";

/** How long one request may take. A bad token is answered with silence by the edge, so this is also the auth failure. */
export const BCF_REQUEST_TIMEOUT_MS = 20_000;

export type BcfMethod = "GET" | "POST" | "PUT";

export interface BcfResponse {
  status: number;
  contentType: string;
  body: Buffer;
  /** The answer's `ETag` header, as sent; null when there is none (lists, third-party servers). */
  etag: string | null;
}

export interface BcfRequestOptions {
  /** Sent as `If-Match` (bcf-api "Preconditions"): the PUT lands only if the topic still has this ETag. PUT only. */
  ifMatch?: string;
}

/**
 * An entity tag as an `If-Match` value: one quoted tag, strong or weak, of
 * visible ASCII only (no `"`, no CR/LF), so it can never split a header.
 */
export const BCF_ETAG_RE = /^(W\/)?"[!#-~]{0,200}"$/;

/** How a request reaches the server: directly with a token (this computer's sign-in, or a given one). */
export interface BcfTransport {
  /** `path` is relative to the BCF base URL (`…/bcf/2.1`) and starts with `/`. */
  request(method: BcfMethod, path: string, body?: unknown, opts?: BcfRequestOptions): Promise<BcfResponse>;
}

/** Refuse an `If-Match` that is not one entity tag, or on anything but a PUT. */
export function checkIfMatch(method: BcfMethod, opts: BcfRequestOptions | undefined): string | null {
  const v = opts?.ifMatch;
  if (v === undefined) return null;
  if (method !== "PUT") throw new BcfError("bad_input", `If-Match is sent on a topic PUT only, not on ${method}.`);
  if (typeof v !== "string" || !BCF_ETAG_RE.test(v)) {
    throw new BcfError("bad_input", `Invalid If-Match ${JSON.stringify(String(v).slice(0, 80))}: expected one quoted entity tag.`);
  }
  return v;
}

export type BcfErrorKind =
  | "not_signed_in"
  | "auth"
  | "forbidden"
  | "not_found"
  | "bad_request"
  | "conflict"
  | "timeout"
  | "server"
  | "transport"
  | "bad_response"
  | "bad_input";

export class BcfError extends Error {
  constructor(
    readonly kind: BcfErrorKind,
    message: string,
    readonly status?: number
  ) {
    super(message);
    this.name = "BcfError";
  }
}

export interface BcfTopic {
  guid: string;
  title: string;
  topic_status: string | null;
  topic_type: string | null;
  labels: string[];
  assigned_to: string | null;
  description: string | null;
  creation_date: string | null;
  modified_date: string | null;
  creation_author: string | null;
  /** Every field the server sent, kept for the whole-topic PUT. */
  raw: Record<string, unknown>;
}

export interface BcfComment {
  guid: string;
  date: string | null;
  author: string | null;
  comment: string;
  viewpoint_guid: string | null;
}

export interface BcfViewpoint {
  guid: string;
  perspective_camera: Record<string, unknown> | null;
  orthogonal_camera: Record<string, unknown> | null;
  hasSnapshot: boolean | null;
}

export function validateBcfProject(raw: unknown): string {
  if (typeof raw !== "string" || !BCF_PROJECT_RE.test(raw)) {
    throw new BcfError("bad_input", `Invalid project id ${JSON.stringify(raw)}: expected a BCF project_id such as P0001`);
  }
  return raw;
}

export function validateBcfGuid(raw: unknown, what = "topic"): string {
  if (typeof raw !== "string" || !BCF_GUID_RE.test(raw)) {
    throw new BcfError("bad_input", `Invalid ${what} guid ${JSON.stringify(raw)}: expected a UUID`);
  }
  return raw.toLowerCase();
}

/**
 * The BCF base URL: an explicit override (a third-party BCF server), else
 * `<api>/bcf/2.1` of the configured Ginnung API.
 */
export function deriveBcfBaseUrl(apiBaseUrl: string, override?: string | null): string {
  const explicit = override?.trim();
  if (explicit) {
    return validateApiBaseUrl(explicit);
  }
  return `${validateApiBaseUrl(apiBaseUrl)}/bcf/2.1`;
}

/** The Ginnung API a BCF base URL belongs to (`<api>/bcf/2.1`); null for another server's layout. */
export function apiOfBcfBase(bcfBaseUrl: string): string | null {
  try {
    const base = validateApiBaseUrl(bcfBaseUrl);
    return base.toLowerCase().endsWith("/bcf/2.1") ? base.slice(0, -"/bcf/2.1".length) : null;
  } catch {
    return null;
  }
}

/** Whether two BCF base URLs name the same server (normalised, case-insensitive origin). */
export function sameBcfBase(a: string, b: string): boolean {
  try {
    const ua = new URL(validateApiBaseUrl(a));
    const ub = new URL(validateApiBaseUrl(b));
    // Scheme and host are case-insensitive; a path is not (two tenants may differ only by case).
    return ua.origin === ub.origin && ua.pathname === ub.pathname;
  } catch {
    return false;
  }
}

/** Status values compare without case: BCF servers publish their own lists. */
export function sameStatus(a: string | null, b: string): boolean {
  return a !== null && a.toLowerCase() === b.toLowerCase();
}

/** Resolved or Closed: a topic the agent must not move again. */
export function isDone(status: string | null): boolean {
  return sameStatus(status, "Resolved") || sameStatus(status, "Closed");
}

// ── The routes a client token may be used on, and nothing more ─────────────

const SEG_P = "[A-Za-z0-9][A-Za-z0-9._~-]{0,127}";
const SEG_G = "[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}";
const TOPIC = `/projects/${SEG_P}/topics/${SEG_G}`;

const ALLOWED_ROUTES: Record<BcfMethod, RegExp[]> = {
  GET: [
    /^\/current-user$/,
    new RegExp(String.raw`^/projects/${SEG_P}/topics\?\$top=\d{1,4}&\$skip=\d{1,7}$`),
    new RegExp(`^${TOPIC}$`),
    new RegExp(`^${TOPIC}/comments$`),
    new RegExp(`^${TOPIC}/viewpoints$`),
    new RegExp(`^${TOPIC}/viewpoints/${SEG_G}/(selection|snapshot)$`),
  ],
  // The only writes: a comment, and the topic itself (its status).
  POST: [new RegExp(`^${TOPIC}/comments$`)],
  PUT: [new RegExp(`^${TOPIC}$`)],
};

/** The agent's tools reach these routes and no others. */
export function isAllowedBcfRoute(method: string, path: string): method is BcfMethod {
  if (!Object.hasOwn(ALLOWED_ROUTES, method)) return false;
  return ALLOWED_ROUTES[method as BcfMethod].some((re) => re.test(path));
}

// ── Transports ──────────────────────────────────────────────────────────

/** Turn a non-2xx answer into an error that tells the agent what to do. */
export function errorForStatus(status: number, body: Buffer): BcfError {
  let serverMessage = "";
  try {
    const parsed = JSON.parse(body.toString("utf-8")) as { message?: unknown };
    if (typeof parsed.message === "string") serverMessage = parsed.message.slice(0, 500);
  } catch {
    // not JSON: no message to add
  }
  const said = serverMessage ? ` (server: ${serverMessage})` : "";
  switch (status) {
    case 401:
      return new BcfError(
        "auth",
        `The BCF server refused the token${said}. Sign in again: run \`lite-step auth login\` or 'Ginnung: Sign In' in VS Code (a device removed in Connected apps is signed out).`,
        status
      );
    case 403:
      return new BcfError("forbidden", `Not allowed${said}. The token needs the bcf:read and bcf:write scopes.`, status);
    case 404:
      return new BcfError("not_found", `Not found${said}: the project or topic does not exist, or it is not yours.`, status);
    case 409:
      return new BcfError("conflict", `Conflict${said}.`, status);
    case 412:
      return new BcfError("conflict", `The topic changed since it was read (HTTP 412)${said}. Read it again before writing.`, status);
    default:
      if (status >= 500) {
        return new BcfError("server", `The BCF server failed (HTTP ${status})${said}. Try again later.`, status);
      }
      return new BcfError("bad_request", `The BCF server refused the request (HTTP ${status})${said}.`, status);
  }
}

/** A transport that sends the client token itself. Used by the extension and the standalone MCP server. */
export class DirectTransport implements BcfTransport {
  private readonly _base: string;

  constructor(
    baseUrl: string,
    private readonly _token: string,
    private readonly _fetch: typeof fetch = fetch,
    private readonly _timeoutMs: number = BCF_REQUEST_TIMEOUT_MS
  ) {
    this._base = validateApiBaseUrl(baseUrl);
    if (!_token.trim()) {
      throw new BcfError("not_signed_in", "Not signed in to Ginnung: run 'Ginnung: Sign In' in VS Code or `lite-step auth login`.");
    }
  }

  async request(method: BcfMethod, path: string, body?: unknown, opts?: BcfRequestOptions): Promise<BcfResponse> {
    if (!path.startsWith("/")) {
      throw new BcfError("bad_input", "BCF path must start with /");
    }
    const ifMatch = checkIfMatch(method, opts);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this._timeoutMs);
    try {
      const headers: Record<string, string> = {
        Authorization: `Bearer ${this._token}`,
        Accept: "application/json, image/png, image/jpeg",
      };
      if (body !== undefined) headers["Content-Type"] = "application/json";
      if (ifMatch !== null) headers["If-Match"] = ifMatch;
      const res = await this._fetch(`${this._base}${path}`, {
        method,
        headers,
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: controller.signal,
        redirect: "error",
      });
      const bytes = await readBounded(res, BCF_RESPONSE_MAX_BYTES);
      return { status: res.status, contentType: res.headers.get("content-type") ?? "", body: bytes, etag: res.headers.get("etag") };
    } catch (err) {
      throw transportError(err, this._timeoutMs);
    } finally {
      clearTimeout(timer);
    }
  }
}

/** Largest answer read: a snapshot (8 MiB on Ginnung) with room for another server's. */
export const BCF_RESPONSE_MAX_BYTES = 16 * 1024 * 1024;

/** Read a body, stopping as soon as it passes `max` bytes. */
async function readBounded(res: Response, max: number): Promise<Buffer> {
  const declared = Number(res.headers.get("content-length"));
  if (Number.isFinite(declared) && declared > max) {
    await res.body?.cancel();
    throw new BcfError("bad_response", `The BCF server's answer is ${declared} bytes, over the ${max}-byte limit.`);
  }
  if (!res.body) return Buffer.alloc(0);
  const chunks: Buffer[] = [];
  let total = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > max) {
      await reader.cancel();
      throw new BcfError("bad_response", `The BCF server's answer is over the ${max}-byte limit.`);
    }
    chunks.push(Buffer.from(value));
  }
  return Buffer.concat(chunks);
}

/** Map a fetch failure to a BcfError whose message carries no request detail (headers hold the token). */
export function transportError(err: unknown, timeoutMs: number): BcfError {
  if (err instanceof BcfError) return err;
  const name = err instanceof Error ? err.name : "";
  if (name === "AbortError" || name === "TimeoutError") {
    return new BcfError(
      "timeout",
      `No answer from the BCF server within ${Math.round(timeoutMs / 1000)} s. Ginnung answers a missing or invalid token with silence: check the sign-in ('Ginnung: Sign In') and the BCF URL.`
    );
  }
  const code = (err as { cause?: { code?: unknown } })?.cause?.code;
  const detail = typeof code === "string" ? " (" + code + ")" : "";
  return new BcfError("transport", `Could not reach the BCF server${detail}. Check the network and the BCF URL.`);
}

// ── Shapes: strict on what we read, everything else ignored ─────────────

function str(v: unknown): string | null {
  return typeof v === "string" ? v : null;
}

function obj(v: unknown): Record<string, unknown> | null {
  return v !== null && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
}

function json(res: BcfResponse, what: string): unknown {
  try {
    return JSON.parse(res.body.toString("utf-8"));
  } catch {
    throw new BcfError("bad_response", `The BCF server sent ${what} that is not JSON (HTTP ${res.status}).`);
  }
}

export function toTopic(v: unknown): BcfTopic {
  const o = obj(v);
  if (!o || typeof o.guid !== "string" || typeof o.title !== "string") {
    throw new BcfError("bad_response", "The BCF server sent a topic without a guid or title.");
  }
  const labels = Array.isArray(o.labels) ? o.labels.filter((l): l is string => typeof l === "string") : [];
  return {
    guid: o.guid,
    title: o.title,
    topic_status: str(o.topic_status),
    topic_type: str(o.topic_type),
    labels,
    assigned_to: str(o.assigned_to),
    description: str(o.description),
    creation_date: str(o.creation_date),
    modified_date: str(o.modified_date),
    creation_author: str(o.creation_author),
    raw: o,
  };
}

function toComment(v: unknown): BcfComment {
  const o = obj(v);
  if (!o || typeof o.guid !== "string" || typeof o.comment !== "string") {
    throw new BcfError("bad_response", "The BCF server sent a comment without a guid or text.");
  }
  return { guid: o.guid, date: str(o.date), author: str(o.author), comment: o.comment, viewpoint_guid: str(o.viewpoint_guid) };
}

function toViewpoint(v: unknown): BcfViewpoint {
  const o = obj(v);
  if (!o || typeof o.guid !== "string") {
    throw new BcfError("bad_response", "The BCF server sent a viewpoint without a guid.");
  }
  const snap = obj(o.snapshot);
  return {
    guid: o.guid,
    perspective_camera: obj(o.perspective_camera),
    orthogonal_camera: obj(o.orthogonal_camera),
    // BCF-API lists `snapshot: {snapshot_type}` when there is one; absent means unknown, not none.
    hasSnapshot: snapshotListed(o, snap),
  };
}

function snapshotListed(o: Record<string, unknown>, snap: Record<string, unknown> | null): boolean | null {
  if (snap) return true;
  return "snapshot" in o ? false : null;
}

function arrayOf<T>(v: unknown, what: string, map: (x: unknown) => T): T[] {
  if (!Array.isArray(v)) {
    throw new BcfError("bad_response", `The BCF server sent ${what} that is not a list.`);
  }
  return v.map(map);
}

/** The fields BCF-API 2.1 accepts on `PUT /topics/{guid}`. `guid` and a non-null `bim_snippet` are refused there. */
const TOPIC_PUT_FIELDS = [
  "topic_type",
  "topic_status",
  "reference_links",
  "title",
  "priority",
  "index",
  "labels",
  "assigned_to",
  "stage",
  "description",
  "due_date",
] as const;

/** The whole-topic body for a PUT that changes only the status. */
export function topicPutBody(topic: BcfTopic, status: BcfStatus): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const key of TOPIC_PUT_FIELDS) {
    if (key in topic.raw && topic.raw[key] !== undefined) out[key] = topic.raw[key];
  }
  out.topic_status = status;
  return out;
}

export const SNAPSHOT_MAX_BYTES = 16 * 1024 * 1024;

export function imageKind(bytes: Buffer): "png" | "jpg" | null {
  if (bytes.length >= 8 && bytes.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))) return "png";
  if (bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) return "jpg";
  return null;
}

export class BcfClient {
  constructor(private readonly _t: BcfTransport) {}

  private async _ok(method: BcfMethod, path: string, body?: unknown): Promise<BcfResponse> {
    const res = await this._t.request(method, path, body);
    if (res.status < 200 || res.status >= 300) {
      throw errorForStatus(res.status, res.body);
    }
    return res;
  }

  private _topicPath(project: string, topic: string): string {
    return `/projects/${encodeURIComponent(validateBcfProject(project))}/topics/${validateBcfGuid(topic)}`;
  }

  async currentUser(): Promise<{ id: string; name: string | null }> {
    const o = obj(json(await this._ok("GET", "/current-user"), "the current user"));
    if (!o || typeof o.id !== "string" || !o.id.trim()) {
      throw new BcfError("bad_response", "The BCF server sent a current user without an id.");
    }
    return { id: o.id, name: str(o.name) };
  }

  /**
   * Every topic of a project, paged until an empty page. A server that ignores
   * `$skip` (the same page again) or a project past the page cap is reported
   * as `truncated`, never silently cut.
   */
  async topics(project: string, pageSize = 100, maxPages = 50): Promise<{ topics: BcfTopic[]; truncated: boolean }> {
    const p = encodeURIComponent(validateBcfProject(project));
    const seen = new Set<string>();
    const out: BcfTopic[] = [];
    let skip = 0;
    for (let page = 0; page < maxPages; page++) {
      const res = await this._ok("GET", `/projects/${p}/topics?$top=${pageSize}&$skip=${skip}`);
      const batch = arrayOf(json(res, "topics"), "topics", toTopic);
      if (batch.length === 0) return { topics: out, truncated: false };
      let fresh = 0;
      for (const t of batch) {
        if (!seen.has(t.guid)) {
          seen.add(t.guid);
          out.push(t);
          fresh++;
        }
      }
      if (fresh === 0) return { topics: out, truncated: true };
      skip += batch.length;
    }
    return { topics: out, truncated: true };
  }

  async topic(project: string, topic: string): Promise<BcfTopic> {
    return (await this._topicRead(project, topic)).topic;
  }

  /** The single topic and its ETag (bcf-api "Preconditions": list entries carry none). */
  private async _topicRead(project: string, topic: string): Promise<{ topic: BcfTopic; etag: string | null }> {
    const res = await this._ok("GET", this._topicPath(project, topic));
    return { topic: toTopic(json(res, "a topic")), etag: res.etag };
  }

  async comments(project: string, topic: string): Promise<BcfComment[]> {
    return arrayOf(json(await this._ok("GET", `${this._topicPath(project, topic)}/comments`), "comments"), "comments", toComment);
  }

  async viewpoints(project: string, topic: string): Promise<BcfViewpoint[]> {
    return arrayOf(json(await this._ok("GET", `${this._topicPath(project, topic)}/viewpoints`), "viewpoints"), "viewpoints", toViewpoint);
  }

  /** The selected elements' IFC GlobalIds; an empty list when the viewpoint has no selection (404). */
  async selection(project: string, topic: string, viewpoint: string): Promise<string[]> {
    const res = await this._t.request("GET", `${this._topicPath(project, topic)}/viewpoints/${validateBcfGuid(viewpoint, "viewpoint")}/selection`);
    if (res.status === 404) return [];
    if (res.status < 200 || res.status >= 300) throw errorForStatus(res.status, res.body);
    const o = obj(json(res, "a selection"));
    const list = o && Array.isArray(o.selection) ? o.selection : [];
    return list.map((c) => str(obj(c)?.ifc_guid)).filter((g): g is string => g !== null);
  }

  /** The snapshot's bytes, or null when the viewpoint has none (404). */
  async snapshot(project: string, topic: string, viewpoint: string): Promise<{ bytes: Buffer; kind: "png" | "jpg" } | null> {
    const res = await this._t.request("GET", `${this._topicPath(project, topic)}/viewpoints/${validateBcfGuid(viewpoint, "viewpoint")}/snapshot`);
    if (res.status === 404) return null;
    if (res.status < 200 || res.status >= 300) throw errorForStatus(res.status, res.body);
    if (res.body.length > SNAPSHOT_MAX_BYTES) {
      throw new BcfError("bad_response", `The snapshot is ${res.body.length} bytes, over the ${SNAPSHOT_MAX_BYTES}-byte limit.`);
    }
    const kind = imageKind(res.body);
    if (!kind) {
      throw new BcfError("bad_response", `The snapshot is not a PNG or JPEG (content-type ${JSON.stringify(res.contentType)}).`);
    }
    return { bytes: res.body, kind };
  }

  async postComment(project: string, topic: string, text: string): Promise<BcfComment> {
    const res = await this._ok("POST", `${this._topicPath(project, topic)}/comments`, { comment: text });
    return toComment(json(res, "the new comment"));
  }

  /**
   * Move a topic to `status`, from a read made right before the write, with
   * `If-Match: <that read's ETag>` (bcf-api "Preconditions", orchestrator#727).
   *
   * - Resolved or Closed in the read: returned untouched (`changed: false`).
   * - 412 (someone wrote in between): the 412 body is the current topic and its
   *   `ETag` the current tag, so it is the fresh read. Done there: `changed: false`.
   *   Else the PUT is sent once more, built from that read (their edit is kept).
   * - A second 412: a `conflict` error. Nothing else is written here, so a
   *   caller's comment, posted before, is never posted again by this method.
   *
   * A server that sends no ETag (a third-party BCF server) gets the PUT without
   * `If-Match`: last writer wins, as BCF-API 2.1 defines it. That is warned.
   */
  async setStatus(project: string, topic: string, status: BcfStatus): Promise<{ topic: BcfTopic; changed: boolean }> {
    const path = this._topicPath(project, topic);
    let read = await this._topicRead(project, topic);
    for (let attempt = 1; ; attempt++) {
      if (isDone(read.topic.topic_status)) return { topic: read.topic, changed: false };
      if (read.etag === null) {
        console.warn(`[Lite-STEP] BCF topic ${read.topic.guid} came without an ETag; its PUT is sent without If-Match (last writer wins)`);
      }
      const opts = read.etag === null ? undefined : { ifMatch: read.etag };
      const res = await this._t.request("PUT", path, topicPutBody(read.topic, status), opts);
      if (res.status >= 200 && res.status < 300) {
        return { topic: toTopic(json(res, "the updated topic")), changed: true };
      }
      if (res.status !== 412) throw errorForStatus(res.status, res.body);
      if (attempt >= 2) {
        console.warn(`[Lite-STEP] BCF topic ${read.topic.guid}: PUT refused with 412 twice; giving up`);
        throw new BcfError(
          "conflict",
          `The topic kept changing while it was being set to ${status} (HTTP 412 twice); its status was not changed. Read it again, then retry.`,
          412
        );
      }
      if (res.etag === null || !BCF_ETAG_RE.test(res.etag)) {
        throw new BcfError("bad_response", "The BCF server refused the write with 412 but sent no usable ETag; its status was not changed. Read it again, then retry.", 412);
      }
      const fresh = toTopic(json(res, "the current topic (412)"));
      if (fresh.guid.toLowerCase() !== read.topic.guid.toLowerCase()) {
        throw new BcfError("bad_response", "The BCF server's 412 answer is a different topic; its status was not changed.", 412);
      }
      console.warn(`[Lite-STEP] BCF topic ${fresh.guid}: PUT refused with 412 (changed since read; now ${JSON.stringify(fresh.topic_status)}); retrying once from the 412 body`);
      read = { topic: fresh, etag: res.etag };
    }
  }
}
