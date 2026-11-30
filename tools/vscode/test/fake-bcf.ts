// A fake BCF-API 2.1 server for the agent tools' tests: the routes the tools
// use, the token rules of Ginnung's edge (a wrong token gets silence, an
// expired one gets 401), and a record of every request.
import * as http from "node:http";

export const TOKEN = "tok-SECRET-do-not-log-4f1c";
export const EXPIRED = "tok-EXPIRED-4f1c";
export const ME = "person@example.com";
export const PNG = Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), Buffer.from("fake-png-body")]);

export const T_MINE = "11111111-1111-4111-8111-111111111111";
export const T_OTHER = "22222222-2222-4222-8222-222222222222";
export const T_NOLABEL = "33333333-3333-4333-8333-333333333333";
export const T_RESOLVED = "44444444-4444-4444-8444-444444444444";
export const VP = "55555555-5555-4555-8555-555555555555";
export const VP_NOSNAP = "66666666-6666-4666-8666-666666666666";

export interface Recorded {
  method: string;
  url: string;
  auth: string | undefined;
  body: unknown;
}

export interface FakeBcf {
  url: string;
  requests: Recorded[];
  topics: Map<string, Record<string, unknown>>;
  comments: Map<string, Array<Record<string, unknown>>>;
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
  close(): Promise<void>;
}

function topic(guid: string, over: Record<string, unknown>): Record<string, unknown> {
  return {
    guid,
    title: `Topic ${guid.slice(0, 4)}`,
    topic_type: "Request",
    topic_status: "Open",
    labels: ["Local agent"],
    assigned_to: ME,
    description: "Add a carport on the east side",
    creation_date: "2026-11-30T10:00:00Z",
    modified_date: "2026-11-30T10:00:00Z",
    creation_author: ME,
    priority: "High",
    due_date: null,
    bim_snippet: null,
    authorization: { topic_actions: ["update"] },
    ...over,
  };
}

export async function startFakeBcf(project = "P0003"): Promise<FakeBcf> {
  const state: FakeBcf = {
    url: "",
    requests: [],
    topics: new Map([
      [T_MINE, topic(T_MINE, { title: "Carport east" })],
      [T_OTHER, topic(T_OTHER, { assigned_to: "someone@example.com" })],
      [T_NOLABEL, topic(T_NOLABEL, { labels: ["Model change"] })],
      [T_RESOLVED, topic(T_RESOLVED, { topic_status: "Resolved" })],
    ]),
    comments: new Map([[T_MINE, [{ guid: "c0c0c0c0-0000-4000-8000-000000000000", date: "2026-11-30T10:01:00Z", author: ME, comment: "Please keep the roof flat", viewpoint_guid: VP, topic_guid: T_MINE }]]]),
    failNextComment: null,
    ignoreSkip: false,
    failNextPut: null,
    failSelection: false,
    hugeSnapshot: null,
    close: async () => undefined,
  };
  let n = 0;
  const server = http.createServer((req, res) => {
    let raw = "";
    req.on("data", (c) => (raw += c));
    req.on("end", () => {
      const auth = req.headers.authorization;
      let body: unknown = undefined;
      if (raw) {
        try {
          body = JSON.parse(raw);
        } catch {
          body = raw;
        }
      }
      state.requests.push({ method: req.method ?? "", url: req.url ?? "", auth, body });
      if (auth === `Bearer ${EXPIRED}`) {
        res.writeHead(401, { "Content-Type": "application/json" }).end(JSON.stringify({ message: "token expired" }));
        return;
      }
      if (auth !== `Bearer ${TOKEN}`) return; // the edge's tarpit: no answer at all
      const json = (status: number, v: unknown) => res.writeHead(status, { "Content-Type": "application/json" }).end(JSON.stringify(v));
      const url = new URL(req.url ?? "/", "file:///");
      const base = "/bcf/2.1";
      if (!url.pathname.startsWith(base)) return json(404, { message: "no" });
      const p = url.pathname.slice(base.length);
      if (p === "/current-user") return json(200, { id: ME, name: "Person" });
      const m = /^\/projects\/([^/]+)\/topics(?:\/([^/]+)(\/.*)?)?$/.exec(p);
      if (m?.[1] !== project) return json(404, { message: "project not found" });
      const [, , guid, rest] = m;
      if (!guid) {
        const all = [...state.topics.values()];
        const top = Number(url.searchParams.get("$top") ?? 100);
        const skip = state.ignoreSkip ? 0 : Number(url.searchParams.get("$skip") ?? 0);
        return json(200, all.slice(skip, skip + top));
      }
      const t = state.topics.get(guid);
      if (!t) return json(404, { message: "topic not found" });
      if (!rest && req.method === "GET") return json(200, t);
      if (!rest && req.method === "PUT") {
        const b = body as Record<string, unknown>;
        if ("guid" in b) return json(400, { message: "guid in body" });
        if (state.failNextPut) {
          const s = state.failNextPut;
          state.failNextPut = null;
          return json(s, { message: "update refused" });
        }
        // Whole-topic replace of the writable fields; server-managed ones are kept.
        const managed = Object.fromEntries(["creation_date", "creation_author", "authorization", "bim_snippet"].map((k) => [k, t[k]]));
        const next = { ...managed, ...b, guid, modified_date: "2026-11-30T12:00:00Z" };
        state.topics.set(guid, next);
        return json(200, next);
      }
      if (rest === "/comments" && req.method === "GET") return json(200, state.comments.get(guid) ?? []);
      if (rest === "/comments" && req.method === "POST") {
        if (state.failNextComment) {
          const s = state.failNextComment;
          state.failNextComment = null;
          return json(s, { message: "comment refused" });
        }
        const c = { guid: `c${String(++n).padStart(7, "0")}-0000-4000-8000-000000000000`, date: "2026-11-30T12:00:00Z", author: ME, comment: (body as { comment: string }).comment, topic_guid: guid, viewpoint_guid: null };
        state.comments.set(guid, [...(state.comments.get(guid) ?? []), c]);
        return json(201, c);
      }
      if (rest === "/viewpoints") {
        return json(200, guid === T_MINE
          ? [
              { guid: VP, perspective_camera: { camera_view_point: { x: 1, y: 2, z: 3 }, camera_direction: { x: 0, y: 1, z: 0 }, camera_up_vector: { x: 0, y: 0, z: 1 }, field_of_view: 60 }, snapshot: { snapshot_type: "png" } },
              { guid: VP_NOSNAP, orthogonal_camera: { view_to_world_scale: 10 } },
            ]
          : []);
      }
      if (rest === `/viewpoints/${VP}/selection` && state.failSelection) return json(500, { message: "selection store down" });
      if (rest === `/viewpoints/${VP}/snapshot` && state.hugeSnapshot) {
        const big = Buffer.concat([PNG, Buffer.alloc(state.hugeSnapshot.bytes)]);
        if (!state.hugeSnapshot.chunked) return res.writeHead(200, { "Content-Type": "image/png" }).end(big);
        res.writeHead(200, { "Content-Type": "image/png", "Transfer-Encoding": "chunked" });
        for (let i = 0; i < big.length; i += 1 << 20) res.write(big.subarray(i, i + (1 << 20)));
        return res.end();
      }
      if (rest === `/viewpoints/${VP}/selection`) return json(200, { selection: [{ ifc_guid: "2O2Fr$t4X7Zf8NOew3FLOH" }] });
      if (rest === `/viewpoints/${VP}/snapshot`) return res.writeHead(200, { "Content-Type": "image/png" }).end(PNG);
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
