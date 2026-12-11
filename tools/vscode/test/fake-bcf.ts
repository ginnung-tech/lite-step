// A fake BCF-API 2.1 server for the agent tools' tests: the routes the tools
// use, the token rules of Ginnung's edge (a wrong token gets silence, an
// expired one gets 401), and a record of every request.
//
// It answers from the bcf-api contract fixtures (test/fixtures/bcf-api/,
// TESTING.md layer 2): topics, comments, viewpoints, the selection, the
// current user and the error bodies are fixture shapes, and a write is checked
// against the contract's write fields. With `captured: true` it serves the
// captured fixtures themselves (project P0001), unchanged.
//
// Preconditions (bcf-api "Preconditions", orchestrator#727, #794): every
// single-topic answer carries an ETag that moves on any write to the topic
// (fields, status, comments). It is served WEAK (`W/"…"`), as staging serves it
// through Cloudflare (captured 2026-12-11); the tag sent back as served, or its
// strong form, holds. A PUT with a stale `If-Match` gets 412 with the current
// topic and its ETag (the shape of the captured `topic-precondition-failed.json`).
import * as http from "node:http";
import { fixture, writeFields } from "./bcf-fixtures";

export const TOKEN = "tok-SECRET-do-not-log-4f1c";
export const EXPIRED = "tok-EXPIRED-4f1c";
export const ME = fixture<{ id: string }>("current-user.json").id;
export const PNG = Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), Buffer.from("fake-png-body")]);

export const T_MINE = "11111111-1111-4111-8111-111111111111";
export const T_OTHER = "22222222-2222-4222-8222-222222222222";
export const T_NOLABEL = "33333333-3333-4333-8333-333333333333";
export const T_RESOLVED = "44444444-4444-4444-8444-444444444444";
export const VP = "55555555-5555-4555-8555-555555555555";
export const VP_NOSNAP = "66666666-6666-4666-8666-666666666666";

/** The captured fixtures' ids (project P0001). */
export const CAPTURED = {
  project: "P0001",
  open: "aaaaaaaa-0000-4000-8000-000000000002",
  resolved: "aaaaaaaa-0000-4000-8000-000000000001",
  viewpoint: "bbbbbbbb-0000-4000-8000-000000000002",
} as const;

export interface Recorded {
  method: string;
  url: string;
  auth: string | undefined;
  ifMatch: string | undefined;
  body: unknown;
}

type Json = Record<string, unknown>;

export interface FakeBcf {
  url: string;
  requests: Recorded[];
  topics: Map<string, Json>;
  comments: Map<string, Json[]>;
  viewpoints: Map<string, Json[]>;
  selections: Map<string, Json>;
  /** The topics the list shows, when not all of them (the captured list predates the open topic). */
  listed: Set<string> | null;
  /** Make the next comment POST fail with this status. */
  failNextComment: number | null;
  /** Answer every topic list with the same page, ignoring $skip. */
  ignoreSkip: boolean;
  /** Make the next topic PUT fail with this status. */
  failNextPut: number | null;
  /** Answer selection requests with 500. */
  failSelection: boolean;
  /** Send this many bytes as the snapshot; `chunked` omits Content-Length so only the streamed count can stop it. */
  hugeSnapshot: { bytes: number; chunked: boolean } | null;
  /** Send no ETag at all (a third-party BCF server). */
  noEtags: boolean;
  /** Send the 412 without its ETag header (a broken server). */
  no412Etag: boolean;
  /** Runs on each topic PUT before its precondition is checked: another writer landing between the read and the write. */
  beforePut: ((guid: string, n: number) => void) | null;
  /** Another writer's change to a topic: moves its ETag like any write. */
  edit(guid: string, patch: Json): void;
  /** The topic's current ETag, as served: weak, as through the edge. */
  etag(guid: string): string;
  close(): Promise<void>;
}

function topic(guid: string, over: Json): Json {
  // The local-agent fixture: what a topic the agent works on looks like on the wire.
  const base = fixture("topic-local-agent.json");
  return {
    ...base,
    guid,
    title: `Topic ${guid.slice(0, 4)}`,
    description: "Add a carport on the east side",
    priority: "High",
    due_date: null,
    ...over,
  };
}

function seedAuthored(state: FakeBcf): void {
  state.topics = new Map([
    [T_MINE, topic(T_MINE, { title: "Carport east" })],
    [T_OTHER, topic(T_OTHER, { assigned_to: "someone@example.com" })],
    [T_NOLABEL, topic(T_NOLABEL, { labels: ["Model change"] })],
    [T_RESOLVED, topic(T_RESOLVED, { topic_status: "Resolved" })],
  ]);
  const [c] = fixture<Json[]>("comments-list.json");
  state.comments = new Map([[T_MINE, [{ ...c, guid: "c0c0c0c0-0000-4000-8000-000000000000", comment: "Please keep the roof flat", topic_guid: T_MINE, viewpoint_guid: VP }]]]);
  const [vp] = fixture<Json[]>("viewpoints-list.json");
  state.viewpoints = new Map([[T_MINE, [{ ...vp, guid: VP }, { guid: VP_NOSNAP, index: 1, orthogonal_camera: { view_to_world_scale: 10 } }]]]);
  state.selections = new Map([[VP, fixture("selection.json")]]);
}

function seedCaptured(state: FakeBcf): void {
  // The list, with the single-topic captures over it.
  const singles = [fixture("topic-open.json"), fixture("topic-resolved.json")];
  const list = fixture<Json[]>("topics-list.json");
  state.topics = new Map(list.map((t) => [t.guid as string, t]));
  state.listed = new Set(list.map((t) => t.guid as string));
  for (const t of singles) state.topics.set(t.guid as string, t);
  state.comments = new Map([[CAPTURED.resolved, fixture<Json[]>("comments-list.json")]]);
  state.viewpoints = new Map([[CAPTURED.open, fixture<Json[]>("viewpoints-list.json")]]);
  state.selections = new Map([[CAPTURED.viewpoint, fixture("selection.json")]]);
}

const TOPIC_WRITE = writeFields("topicWrite");
const COMMENT_WRITE = writeFields("commentWrite");

/** A write body the contract refuses, as the server's error body; null when it passes the field check. */
function refuseWrite(body: unknown, rules: { allowed: Set<string>; required: string[] }): Json | null {
  if (body === null || typeof body !== "object" || Array.isArray(body)) return fixture("error-unknown-field.json");
  const b = body as Json;
  if ("guid" in b) return fixture("error-guid-in-body.json");
  const unknown = Object.keys(b).find((k) => !rules.allowed.has(k));
  if (unknown !== undefined) return { message: `unknown field "${unknown}"` };
  const missing = rules.required.find((k) => typeof b[k] !== "string" || !(b[k] as string).trim());
  if (missing !== undefined) return missing === "comment" ? fixture("error-comment-empty.json") : { message: `${missing} is required` };
  return null;
}

/**
 * If-Match against the current tag as the server compares it (orchestrator#794):
 * `*`, or a list of entity tags, each holding when it is the current tag as served
 * (weak) or its strong form. Malformed: "bad".
 */
function ifMatchHolds(header: string, current: string): boolean | "bad" {
  if (header.trim() === "*") return true;
  const tags = header.split(",").map((t) => t.trim());
  if (tags.some((t) => !/^(W\/)?"[^"]*"$/.test(t))) return "bad";
  const strong = current.replace(/^W\//, "");
  return tags.some((t) => t === current || t === strong);
}

export async function startFakeBcf(opts: { project?: string; captured?: boolean } = {}): Promise<FakeBcf> {
  const project = opts.project ?? (opts.captured ? CAPTURED.project : "P0003");
  const versions = new Map<string, number>();
  const bump = (guid: string) => versions.set(guid, (versions.get(guid) ?? 1) + 1);
  const state: FakeBcf = {
    url: "",
    requests: [],
    topics: new Map(),
    comments: new Map(),
    viewpoints: new Map(),
    selections: new Map(),
    listed: null,
    failNextComment: null,
    ignoreSkip: false,
    failNextPut: null,
    failSelection: false,
    hugeSnapshot: null,
    noEtags: false,
    no412Etag: false,
    beforePut: null,
    edit(guid, patch) {
      const t = state.topics.get(guid);
      if (!t) throw new Error(`fake: no topic ${guid}`);
      state.topics.set(guid, { ...t, ...patch, modified_date: "2026-11-30T11:30:00Z", modified_author: "someone@example.com" });
      bump(guid);
    },
    etag: (guid) => `W/"${guid.slice(0, 8)}-v${versions.get(guid) ?? 1}"`,
    close: async () => undefined,
  };
  if (opts.captured) seedCaptured(state);
  else seedAuthored(state);

  let n = 0;
  let puts = 0;
  const server = http.createServer((req, res) => {
    let raw = "";
    req.on("data", (c) => (raw += c));
    req.on("end", () => {
      const auth = req.headers.authorization;
      const ifMatch = req.headers["if-match"];
      let body: unknown = undefined;
      if (raw) {
        try {
          body = JSON.parse(raw);
        } catch {
          body = raw;
        }
      }
      state.requests.push({ method: req.method ?? "", url: req.url ?? "", auth, ifMatch, body });
      if (auth === `Bearer ${EXPIRED}`) {
        res.writeHead(401, { "Content-Type": "application/json" }).end(JSON.stringify({ message: "token expired" }));
        return;
      }
      if (auth !== `Bearer ${TOKEN}`) return; // the edge's tarpit: no answer at all
      const json = (status: number, v: unknown, etag?: string) => {
        const headers: Record<string, string> = { "Content-Type": "application/json" };
        if (etag !== undefined && !state.noEtags) headers.ETag = etag;
        res.writeHead(status, headers).end(JSON.stringify(v));
      };
      const url = new URL(req.url ?? "/", "file:///");
      const base = "/bcf/2.1";
      if (!url.pathname.startsWith(base)) return json(404, { message: "no" });
      const p = url.pathname.slice(base.length);
      if (p === "/current-user") return json(200, fixture("current-user.json"));
      const m = /^\/projects\/([^/]+)\/topics(?:\/([^/]+)(\/.*)?)?$/.exec(p);
      if (m?.[1] !== project) return json(404, { message: fixture<{ message: string }>("error-project-not-found.json").message.replace("P0999", m?.[1] ?? "") });
      const [, , guid, rest] = m;
      if (!guid) {
        const all = [...state.topics.values()].filter((t) => !state.listed || state.listed.has(t.guid as string));
        const top = Number(url.searchParams.get("$top") ?? 100);
        const skip = state.ignoreSkip ? 0 : Number(url.searchParams.get("$skip") ?? 0);
        return json(200, all.slice(skip, skip + top));
      }
      const t = state.topics.get(guid);
      if (!t) {
        const msg = fixture<{ message: string }>("error-topic-not-found.json").message.replace(/[0-9a-f-]{36}/, guid).replace("P0001", project);
        return json(404, { message: msg });
      }
      if (!rest && req.method === "GET") return json(200, t, state.etag(guid));
      if (!rest && req.method === "PUT") {
        state.beforePut?.(guid, ++puts);
        const now = state.topics.get(guid)!;
        if (typeof ifMatch === "string") {
          const holds = ifMatchHolds(ifMatch, state.etag(guid));
          if (holds === "bad") return json(400, { message: "malformed If-Match" });
          if (!holds) {
            // Nothing written; the current topic and its ETag.
            return state.no412Etag ? json(412, now) : json(412, now, state.etag(guid));
          }
        }
        const refused = refuseWrite(body, TOPIC_WRITE);
        if (refused) return json(400, refused);
        if (state.failNextPut) {
          const s = state.failNextPut;
          state.failNextPut = null;
          return json(s, { message: "update refused" });
        }
        // Whole-topic replace of the writable fields; server-managed ones are kept.
        const managed = Object.fromEntries(["creation_date", "creation_author", "authorization", "bim_snippet"].map((k) => [k, now[k]]));
        const next = { ...managed, ...(body as Json), guid, modified_date: "2026-11-30T12:00:00Z", modified_author: ME };
        state.topics.set(guid, next);
        bump(guid);
        return json(200, next, state.etag(guid));
      }
      if (rest === "/comments" && req.method === "GET") return json(200, state.comments.get(guid) ?? []);
      if (rest === "/comments" && req.method === "POST") {
        const refused = refuseWrite(body, COMMENT_WRITE);
        if (refused) return json(400, refused);
        if (state.failNextComment) {
          const s = state.failNextComment;
          state.failNextComment = null;
          return json(s, { message: "comment refused" });
        }
        const c = {
          ...fixture("comment-created.json"),
          guid: `c${String(++n).padStart(7, "0")}-0000-4000-8000-000000000000`,
          date: "2026-11-30T12:00:00Z",
          author: ME,
          comment: (body as { comment: string }).comment,
          topic_guid: guid,
          viewpoint_guid: null,
        };
        state.comments.set(guid, [...(state.comments.get(guid) ?? []), c]);
        bump(guid); // a comment is a write to the topic: its ETag moves
        return json(201, c);
      }
      if (rest === "/viewpoints" && req.method === "GET") return json(200, state.viewpoints.get(guid) ?? []);
      const vm = /^\/viewpoints\/([^/]+)\/(selection|snapshot)$/.exec(rest ?? "");
      const vp = vm && (state.viewpoints.get(guid) ?? []).find((v) => v.guid === vm[1]);
      if (vm && vp && req.method === "GET") {
        if (vm[2] === "selection") {
          if (state.failSelection) return json(500, { message: "selection store down" });
          const sel = state.selections.get(vm[1]);
          return sel ? json(200, sel) : json(404, { message: "no selection" });
        }
        if (!vp.snapshot) return json(404, { message: "no snapshot" });
        if (state.hugeSnapshot) {
          const big = Buffer.concat([PNG, Buffer.alloc(state.hugeSnapshot.bytes)]);
          if (!state.hugeSnapshot.chunked) return res.writeHead(200, { "Content-Type": "image/png" }).end(big);
          res.writeHead(200, { "Content-Type": "image/png", "Transfer-Encoding": "chunked" });
          for (let i = 0; i < big.length; i += 1 << 20) res.write(big.subarray(i, i + (1 << 20)));
          return res.end();
        }
        return res.writeHead(200, { "Content-Type": "image/png" }).end(PNG);
      }
      if (rest?.startsWith("/viewpoints/")) return json(404, { message: "none" });
      return json(405, { message: "not served" });
    });
  });
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  const addr = server.address() as { port: number };
  state.url = `http://127.0.0.1:${addr.port}/bcf/2.1`;
  state.close = () =>
    new Promise((r) => {
      server.closeAllConnections();
      server.close(() => r());
    });
  return state;
}
