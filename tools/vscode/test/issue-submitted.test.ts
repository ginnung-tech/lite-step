// `issue.submitted` (local-bridge): strict validation, and the nudge the user
// sees, routed by the open folder's ginnung.json. Never starts the agent.
import { describe, test } from "node:test";
import assert from "node:assert/strict";
import * as os from "node:os";
import * as path from "node:path";
import { BcfClient, type BcfResponse, type BcfTransport } from "../src/bcf-client";
import { parseGinnungProject } from "../src/ginnung-project";
import { OPEN_FOR_AGENT, SHOW_SUMMARY, handleIssueSubmitted, parseIssueSubmitted, type IssueNudgeUi } from "../src/issue-submitted";

const TOPIC = "11111111-1111-4111-8111-111111111111";
const BASE = "https://api.ginnung.tech/bcf/2.1";
const VALID = { type: "issue.submitted", project: "P0003", topic: TOPIC, bcfBaseUrl: BASE, title: "Carport east" };

describe("parseIssueSubmitted", () => {
  test("accepts exactly the contract's frame", () => {
    assert.deepEqual(parseIssueSubmitted({ ...VALID, topic: TOPIC.toUpperCase() }), VALID);
  });

  test("refuses unknown fields, missing or malformed ones", () => {
    const cases: Array<[unknown, RegExp]> = [
      [{ ...VALID, token: "x" }, /unknown field "token"/],
      [{ ...VALID, version: "1.4" }, /unknown field "version"/],
      [(({ title, ...rest }) => rest)(VALID), /title/],
      [{ ...VALID, topic: "not-a-guid" }, /not a guid/],
      [{ ...VALID, project: "../P1" }, /project/],
      [{ ...VALID, bcfBaseUrl: "http://evil.example/bcf/2.1" }, /https/],
      [{ ...VALID, bcfBaseUrl: "https://u:p@api.ginnung.tech/bcf/2.1" }, /credentials/],
      [{ ...VALID, title: "a\nb" }, /control/],
      [{ ...VALID, title: "x".repeat(301) }, /1-300/],
      [{ ...VALID, title: 7 }, /title/],
      [[VALID], /object/],
    ];
    for (const [frame, re] of cases) {
      assert.throws(() => parseIssueSubmitted(frame), re, JSON.stringify(frame));
    }
  });
});

interface Recorded {
  shown: Array<{ message: string; actions: string[] }>;
  opened: string[];
  copied: string[];
  warned: string[];
  clientAsked: number;
  requests: string[];
}

function harness(opts: { press?: string; folders?: Array<string | null | "error" | { projectId: string; bcf: string }>; configured?: string; signedIn?: boolean }) {
  const rec: Recorded = { shown: [], opened: [], copied: [], warned: [], clientAsked: 0, requests: [] };
  const ui: IssueNudgeUi = {
    showInformation: async (message, ...actions) => {
      rec.shown.push({ message, actions });
      return actions.length ? opts.press : undefined;
    },
    openMarkdown: async (t) => void rec.opened.push(t),
    copy: async (t) => void rec.copied.push(t),
    warn: (m) => void rec.warned.push(m),
  };
  const transport: BcfTransport = {
    request: async (method, p): Promise<BcfResponse> => {
      rec.requests.push(`${method} ${p}`);
      const json = (v: unknown): BcfResponse => ({ status: 200, contentType: "application/json", body: Buffer.from(JSON.stringify(v)), etag: null });
      if (p.endsWith("/comments")) return json([]);
      if (p.endsWith("/viewpoints")) return json([]);
      return json({ guid: TOPIC, title: "Carport east", topic_status: "Open", labels: ["Local agent"], description: "East side, flat roof" });
    },
  };
  const file = path.join(os.tmpdir(), "ginnung.json");
  const folders = (opts.folders ?? ["P0003"]).map((id) => {
    if (id === "error") return { project: null, error: "ginnung.json: schemaVersion 9 is not supported" };
    if (id === null) return { project: null };
    if (typeof id === "string") return { project: parseGinnungProject(JSON.stringify({ schemaVersion: 1, projectId: id }), file) };
    return { project: parseGinnungProject(JSON.stringify({ schemaVersion: 1, projectId: id.projectId, bcf: { baseUrl: BASE, projectId: id.bcf } }), file) };
  });
  const deps = {
    folders: () => folders,
    configuredBcfBaseUrl: () => opts.configured ?? BASE,
    client: async () => {
      rec.clientAsked++;
      return opts.signedIn === false ? null : new BcfClient(transport);
    },
    tempDir: os.tmpdir(),
  };
  return { rec, run: () => handleIssueSubmitted(parseIssueSubmitted(VALID), ui, deps) };
}

describe("handleIssueSubmitted", () => {
  test("this folder's project: '1 modelling issue ready', the action copies the prompt and opens the fetched summary", async () => {
    const { rec, run } = harness({ press: OPEN_FOR_AGENT });
    const out = await run();
    assert.equal(out.route, "this-project");
    assert.equal(rec.shown[0].message, "1 modelling issue ready: Carport east");
    assert.deepEqual(rec.shown[0].actions, [OPEN_FOR_AGENT]);
    assert.deepEqual(rec.copied, [`Resolve Ginnung issue ${TOPIC} in P0003`]);
    assert.equal(out.summary, "fetched");
    assert.match(rec.opened[0], /# Carport east[\s\S]*East side, flat roof[\s\S]*Resolve Ginnung issue/);
    assert.ok(rec.requests.every((r) => r.startsWith("GET ")), "the nudge only reads");
  });

  test("dismissed: nothing is fetched, copied or opened, and no agent is started", async () => {
    const { rec, run } = harness({ press: undefined });
    const out = await run();
    assert.equal(out.action, undefined);
    assert.equal(rec.clientAsked, 0);
    assert.deepEqual([rec.copied, rec.opened, rec.requests], [[], [], []]);
  });

  test("another project's issue is shown as such and not routed to this agent", async () => {
    const { rec, run } = harness({ press: SHOW_SUMMARY, folders: ["P0009"] });
    const out = await run();
    assert.equal(out.route, "other-project");
    assert.match(rec.shown[0].message, /^Issue for another project \(P0003\): Carport east/);
    assert.deepEqual(rec.shown[0].actions, [SHOW_SUMMARY]);
    assert.deepEqual(rec.copied, [], "no prompt for this agent");
    assert.equal(out.summary, "fetched");
  });

  test("no ginnung.json open: says no project folder is open, no prompt copied; a refused descriptor warns", async () => {
    const { rec, run } = harness({ press: SHOW_SUMMARY, folders: [null, "error"] });
    const out = await run();
    assert.equal(out.route, "no-project");
    assert.match(rec.shown[0].message, /No Ginnung project folder is open/);
    assert.deepEqual(rec.copied, []);
    assert.ok(rec.warned.some((w) => /schemaVersion 9/.test(w)));
  });

  test("an issue on another BCF server is not fetched with the user's token", async () => {
    const { rec, run } = harness({ press: OPEN_FOR_AGENT, configured: "https://bcf.example.com/bcf/2.1" });
    const out = await run();
    assert.equal(out.summary, "message-only");
    assert.equal(rec.clientAsked, 0);
    assert.equal(rec.requests.length, 0);
    assert.ok(rec.warned.some((w) => /not your BCF server/.test(w)));
  });

  test("not signed in: the summary says so instead of failing silently, and the copied prompt is still confirmed", async () => {
    const { rec, run } = harness({ press: OPEN_FOR_AGENT, signedIn: false });
    const out = await run();
    assert.equal(out.summary, "message-only");
    assert.match(rec.opened[0], /not signed in to Ginnung.*Ginnung: Sign In/);
    assert.ok(rec.shown.some((s) => /^Prompt copied/.test(s.message)));
  });

  test("this folder's issue is read through its descriptor's BCF project", async () => {
    const { rec, run } = harness({ press: OPEN_FOR_AGENT, folders: [{ projectId: "P0003", bcf: "a1b2c3" }] });
    const out = await run();
    assert.equal(out.route, "this-project");
    assert.ok(rec.requests.length > 0 && rec.requests.every((r) => r.includes("/projects/a1b2c3/")), rec.requests.join("; "));
  });
});
