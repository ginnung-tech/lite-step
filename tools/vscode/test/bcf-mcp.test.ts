// The local agent's BCF tools (ARCHITECTURE §5m): against a fake BCF server,
// in-process and as the bundled stdio MCP server, directly and through the
// VS Code broker. The token must never show up in a result or a log.
import { after, before, beforeEach, describe, test } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import * as readline from "node:readline";
import { PassThrough } from "node:stream";
import { BcfClient, BcfError, type BcfTransport, DirectTransport, isAllowedBcfRoute, sameBcfBase } from "../src/bcf-client";
import { BrokerTransport, FallbackTransport, resolveTransport } from "../src/bcf-mcp";
import { serveMcp } from "../src/mcp-stdio";
import { callTool, type ToolContext } from "../src/bcf-tools";
import { parseGinnungProject } from "../src/ginnung-project";
import { GitCredentialBroker } from "../src/git-credential-broker";
import { CAPTURED, EXPIRED, ME, PNG, T_MINE, T_NOLABEL, T_OTHER, T_RESOLVED, TOKEN, VP, VP_NOSNAP, startFakeBcf, type FakeBcf } from "./fake-bcf";
import { VENDORED, contractsDir, driftFrom, fixture, writeFields } from "./bcf-fixtures";

const MCP = path.resolve(__dirname, "..", "out", "bcf-mcp.js");

let fake: FakeBcf;
let tmp: string;
const logs: string[] = [];
const origLog = console.log;
const origWarn = console.warn;
const origError = console.error;

function client(token = TOKEN, timeoutMs = 2000): BcfClient {
  return new BcfClient(new DirectTransport(fake.url, token, fetch, timeoutMs));
}

function project(id = "P0003", bcfBase?: string) {
  const json: Record<string, unknown> = { schemaVersion: 1, projectId: id, name: "Carport" };
  if (bcfBase) json.bcf = { baseUrl: bcfBase, projectId: id };
  return parseGinnungProject(JSON.stringify(json), path.join(tmp, "ginnung.json"));
}

function ctx(over: Partial<ToolContext> = {}): ToolContext {
  return { project: project(), tempDir: tmp, ...over };
}

function assertNoToken(text: string, where: string) {
  assert.ok(!text.includes(TOKEN), `the token leaked into ${where}`);
  assert.ok(!text.includes(TOKEN.slice(4, 20)), `part of the token leaked into ${where}`);
}

describe("BCF agent tools", { timeout: 30000 }, () => {
  before(async () => {
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), "bcf-mcp-test-"));
    const capture = (...a: unknown[]) => logs.push(a.map(String).join(" "));
    console.log = capture;
    console.warn = capture;
    console.error = capture;
  });
  after(async () => {
    await fake?.close();
    console.log = origLog;
    console.warn = origWarn;
    console.error = origError;
    fs.rmSync(tmp, { recursive: true, force: true });
  });
  beforeEach(async () => {
    if (fake) await fake.close();
    fake = await startFakeBcf();
  });

  test("list_issues: Open, assigned to me, labelled Local agent, in the folder's project by default", async () => {
    const r = await callTool(client(), "list_issues", {}, ctx());
    assert.ok(r.ok, JSON.stringify(r));
    const v = r.value as { issues: Array<{ topic: string; project: string }>; filter: { assignedTo: string; project: string } };
    assert.deepEqual(v.issues.map((i) => i.topic), [T_MINE]);
    assert.equal(v.filter.project, "P0003");
    assert.equal(v.filter.assignedTo, ME);
    assert.ok(fake.requests.some((q) => q.url === "/bcf/2.1/current-user"));

    // The filters are each real: widening one brings exactly its topic back.
    const anyone = await callTool(client(), "list_issues", { assignedToMe: false }, ctx());
    assert.ok(anyone.ok);
    assert.deepEqual((anyone.value as { issues: Array<{ topic: string }> }).issues.map((i) => i.topic).sort(), [T_MINE, T_OTHER].sort());
    const anyLabel = await callTool(client(), "list_issues", { label: "" }, ctx());
    assert.deepEqual((anyLabel.ok && (anyLabel.value as { issues: Array<{ topic: string }> }).issues.map((i) => i.topic).sort()), [T_MINE, T_NOLABEL].sort());
    const resolved = await callTool(client(), "list_issues", { status: "Resolved" }, ctx());
    assert.deepEqual((resolved.ok && (resolved.value as { issues: Array<{ topic: string }> }).issues.map((i) => i.topic)), [T_RESOLVED]);
  });

  test("list_issues refuses unknown arguments and bad values", async () => {
    for (const bad of [{ nope: 1 }, { status: "Done" }, { assignedToMe: "yes" }, { project: "../x" }]) {
      const r = await callTool(client(), "list_issues", bad, ctx());
      assert.equal(r.ok, false, JSON.stringify(bad));
      assert.equal(!r.ok && r.kind, "bad_input");
    }
  });

  test("a server that ignores $skip is reported as truncated, not looped or silently cut", async () => {
    fake.ignoreSkip = true;
    const r = await callTool(client(), "list_issues", {}, ctx());
    assert.ok(r.ok);
    assert.equal((r.value as { truncated: boolean }).truncated, true);
  });

  test("get_issue: description, comments, camera, selection, and the snapshot saved as a PNG file", async () => {
    const r = await callTool(client(), "get_issue", { topic: T_MINE }, ctx());
    assert.ok(r.ok, JSON.stringify(r));
    const d = r.value as {
      title: string;
      description: string;
      comments: Array<{ comment: string }>;
      viewpoints: Array<{ guid: string; camera: { kind: string } | null; selection: string[]; snapshotPath: string | null; snapshotNote?: string }>;
    };
    assert.equal(d.title, "Carport east");
    assert.equal(d.description, "Add a carport on the east side");
    assert.deepEqual(d.comments.map((c) => c.comment), ["Please keep the roof flat"]);
    const [vp, noSnap] = d.viewpoints;
    assert.equal(vp.guid, VP);
    assert.equal(vp.camera?.kind, "perspective");
    assert.deepEqual(vp.selection, fixture<{ selection: Array<{ ifc_guid: string }> }>("selection.json").selection.map((c) => c.ifc_guid));
    assert.ok(vp.snapshotPath && vp.snapshotPath.endsWith(".png"));
    assert.deepEqual(fs.readFileSync(vp.snapshotPath), PNG);
    assert.equal(noSnap.guid, VP_NOSNAP);
    assert.equal(noSnap.camera?.kind, "orthogonal");
    assert.equal(noSnap.snapshotPath, null);
    assert.equal(noSnap.snapshotNote, "none");
  });

  test("get_issue keeps the issue when a selection cannot be read, and says so", async () => {
    fake.failSelection = true;
    const r = await callTool(client(), "get_issue", { topic: T_MINE }, ctx());
    assert.ok(r.ok, JSON.stringify(r));
    const vp = (r.value as { title: string; viewpoints: Array<{ selection: string[]; selectionNote?: string; snapshotPath: string | null }> }).viewpoints[0];
    assert.deepEqual(vp.selection, []);
    assert.match(vp.selectionNote ?? "", /selection could not be read/);
    assert.ok(vp.snapshotPath);
  });

  test("each get_issue saves its snapshots in a new private folder", async () => {
    const paths = [];
    for (let i = 0; i < 2; i++) {
      const r = await callTool(client(), "get_issue", { topic: T_MINE }, ctx());
      assert.ok(r.ok);
      paths.push((r.value as { viewpoints: Array<{ snapshotPath: string }> }).viewpoints[0].snapshotPath);
    }
    assert.notEqual(path.dirname(paths[0]), path.dirname(paths[1]));
    if (process.platform !== "win32") assert.equal(fs.statSync(path.dirname(paths[0])).mode & 0o077, 0);
  });

  for (const chunked of [false, true]) {
    test(`an oversized answer is refused while it is read, and reported (${chunked ? "no Content-Length" : "declared length"})`, async () => {
      fake.hugeSnapshot = { bytes: 17 * 1024 * 1024, chunked };
      const r = await callTool(client(), "get_issue", { topic: T_MINE }, ctx());
      assert.ok(r.ok);
      const vp = (r.value as { viewpoints: Array<{ snapshotPath: string | null; snapshotNote?: string }> }).viewpoints[0];
      assert.equal(vp.snapshotPath, null);
      assert.match(vp.snapshotNote ?? "", /over the \d+-byte limit/);
      // The transport itself stops reading: nothing past the limit is ever buffered or relayed.
      const transport = new DirectTransport(fake.url, TOKEN, fetch, 5000);
      await assert.rejects(
        transport.request("GET", `/projects/P0003/topics/${T_MINE}/viewpoints/${VP}/snapshot`),
        (e: unknown) => e instanceof BcfError && e.kind === "bad_response" && /limit/.test(e.message)
      );
    });
  }

  test("comment posts the text, and nothing else is written", async () => {
    const r = await callTool(client(), "comment", { topic: T_MINE, text: "  Done in abc123  " }, ctx());
    assert.ok(r.ok, JSON.stringify(r));
    const posts = fake.requests.filter((q) => q.method !== "GET");
    assert.deepEqual(posts.map((q) => [q.method, q.url, q.body]), [["POST", `/bcf/2.1/projects/P0003/topics/${T_MINE}/comments`, { comment: "Done in abc123" }]]);
    const empty = await callTool(client(), "comment", { topic: T_MINE, text: "   " }, ctx());
    assert.equal(empty.ok, false);
    const long = await callTool(client(), "comment", { topic: T_MINE, text: "x".repeat(10_001) }, ctx());
    assert.equal(long.ok, false);
  });

  test("resolve: comment first, then a whole-topic PUT that changes only the status", async () => {
    const r = await callTool(client(), "resolve", { topic: T_MINE, comment: "Carport added, commit abc123" }, ctx());
    assert.ok(r.ok, JSON.stringify(r));
    assert.equal((r.value as { status: string }).status, "Resolved");
    const writes = fake.requests.filter((q) => q.method !== "GET");
    assert.deepEqual(writes.map((q) => q.method), ["POST", "PUT"]);
    const put = writes[1].body as Record<string, unknown>;
    assert.equal(put.topic_status, "Resolved");
    assert.equal(put.title, "Carport east");
    assert.equal(put.description, "Add a carport on the east side");
    assert.deepEqual(put.labels, ["Local agent"]);
    assert.equal(put.assigned_to, ME);
    assert.equal(put.priority, "High");
    for (const k of ["guid", "bim_snippet", "authorization", "creation_date", "modified_date", "creation_author", "modified_author"]) {
      assert.ok(!(k in put), `${k} must not be in the PUT`);
    }
    const stored = fake.topics.get(T_MINE)!;
    assert.equal(stored.topic_status, "Resolved");
    assert.equal(stored.title, "Carport east");
    assert.equal(stored.creation_author, ME);
  });

  test("resolve: a status write that fails after the comment says the comment landed", async () => {
    fake.failNextPut = 500;
    const r = await callTool(client(), "resolve", { topic: T_MINE, comment: "Carport added" }, ctx());
    assert.equal(r.ok, false);
    const posted = fake.comments.get(T_MINE)!.at(-1)!.guid as string;
    assert.match(!r.ok ? r.error : "", new RegExp(`comment was posted \\(${posted}\\).*without a comment`));
  });

  test("statuses compare without case: a server's lower-case open is listed, its closed is not reopened", async () => {
    fake.topics.get(T_MINE)!.topic_status = "open";
    const r = await callTool(client(), "list_issues", {}, ctx());
    assert.deepEqual(r.ok && (r.value as { issues: Array<{ topic: string }> }).issues.map((i) => i.topic), [T_MINE]);
    fake.topics.get(T_MINE)!.topic_status = "closed";
    const done = await callTool(client(), "resolve", { topic: T_MINE }, ctx());
    assert.equal(done.ok && (done.value as { alreadyDone: boolean }).alreadyDone, true);
    assert.ok(!fake.requests.some((q) => q.method === "PUT"));
  });

  test("resolve does not resolve when its comment fails, and leaves a topic someone already resolved alone", async () => {
    fake.failNextComment = 500;
    const r = await callTool(client(), "resolve", { topic: T_MINE, comment: "x" }, ctx());
    assert.equal(r.ok, false);
    assert.ok(!fake.requests.some((q) => q.method === "PUT"), "no PUT after a failed comment");
    assert.equal(fake.topics.get(T_MINE)?.topic_status, "Open");

    const done = await callTool(client(), "resolve", { topic: T_RESOLVED }, ctx());
    assert.ok(done.ok);
    assert.equal((done.value as { alreadyDone: boolean }).alreadyDone, true);
    assert.ok(!fake.requests.some((q) => q.method === "PUT"));
  });

  // ── Preconditions: If-Match on the status PUT (bcf-api "Preconditions", orchestrator#727) ──

  const puts = () => fake.requests.filter((q) => q.method === "PUT");
  const commentPosts = () => fake.requests.filter((q) => q.method === "POST" && q.url.endsWith("/comments"));

  test("resolve sends the ETag of its single-topic read as If-Match", async () => {
    const before = fake.etag(T_MINE);
    const r = await callTool(client(), "resolve", { topic: T_MINE }, ctx());
    assert.ok(r.ok, JSON.stringify(r));
    assert.deepEqual(puts().map((q) => q.ifMatch), [before]);
    assert.notEqual(fake.etag(T_MINE), before, "the PUT moved the ETag");
    // The read right before it is the single topic (a list entry carries no ETag).
    const reads = fake.requests.filter((q) => q.method === "GET");
    assert.equal(reads.at(-1)?.url, `/bcf/2.1/projects/P0003/topics/${T_MINE}`);
  });

  test("resolve after its own comment: the comment moves the ETag, the read comes after it, and the PUT lands first time", async () => {
    const r = await callTool(client(), "resolve", { topic: T_MINE, comment: "Carport added" }, ctx());
    assert.ok(r.ok, JSON.stringify(r));
    assert.deepEqual(fake.requests.filter((q) => q.method !== "GET").map((q) => q.method), ["POST", "PUT"]);
    assert.equal(puts()[0].ifMatch, `"${T_MINE.slice(0, 8)}-v2"`);
  });

  test("412, still open: the 412 body is the fresh read, and the PUT is sent once more with its ETag, keeping the other edit", async () => {
    fake.beforePut = (guid, n) => {
      if (n === 1) fake.edit(guid, { title: "Carport east, 600 mm wider" });
    };
    const r = await callTool(client(), "resolve", { topic: T_MINE, comment: "Carport added" }, ctx());
    assert.ok(r.ok, JSON.stringify(r));
    assert.equal((r.value as { status: string }).status, "Resolved");
    assert.equal(puts().length, 2);
    const [first, second] = puts();
    assert.notEqual(first.ifMatch, second.ifMatch);
    assert.equal(second.ifMatch, `"${T_MINE.slice(0, 8)}-v3"`, "the retry matches the 412's ETag");
    assert.equal((second.body as { title: string }).title, "Carport east, 600 mm wider", "the retry is built from the 412 body");
    const stored = fake.topics.get(T_MINE)!;
    assert.equal(stored.title, "Carport east, 600 mm wider");
    assert.equal(stored.topic_status, "Resolved");
    assert.equal(fake.requests.filter((q) => q.method === "GET").length, 1, "no extra read: the 412 answer is the read");
    assert.equal(commentPosts().length, 1);
  });

  for (const done of ["Resolved", "Closed"]) {
    test(`412, someone set it ${done} meanwhile: left alone, alreadyDone, no second PUT`, async () => {
      fake.beforePut = (guid) => fake.edit(guid, { topic_status: done });
      const r = await callTool(client(), "resolve", { topic: T_MINE, comment: "Carport added" }, ctx());
      assert.ok(r.ok, JSON.stringify(r));
      assert.deepEqual(r.value, { project: "P0003", topic: T_MINE, status: done, comment: fake.comments.get(T_MINE)!.at(-1)!.guid, alreadyDone: true });
      assert.equal(puts().length, 1);
      assert.equal(fake.topics.get(T_MINE)!.topic_status, done);
      assert.equal(commentPosts().length, 1);
    });
  }

  test("a second 412: a conflict error, the comment posted once, and the advice to call resolve again without one", async () => {
    let n = 0;
    fake.beforePut = (guid) => fake.edit(guid, { title: `edited ${++n}` });
    const r = await callTool(client(), "resolve", { topic: T_MINE, comment: "Carport added" }, ctx());
    assert.equal(r.ok, false);
    assert.equal(!r.ok && r.kind, "conflict");
    const posted = fake.comments.get(T_MINE)!.at(-1)!.guid as string;
    assert.match(!r.ok ? r.error : "", new RegExp(`comment was posted \\(${posted}\\).*412 twice.*without a comment`));
    assert.equal(puts().length, 2, "one retry, never a third PUT");
    assert.equal(commentPosts().length, 1, "the comment is never posted twice");
    assert.equal(fake.topics.get(T_MINE)!.topic_status, "Open");

    // Called again without a comment, as the error says: it lands, and still one comment.
    fake.beforePut = null;
    const again = await callTool(client(), "resolve", { topic: T_MINE }, ctx());
    assert.ok(again.ok, JSON.stringify(again));
    assert.equal(commentPosts().length, 1);
    assert.equal(fake.topics.get(T_MINE)!.topic_status, "Resolved");
  });

  test("a 412 without an ETag is not retried blind", async () => {
    fake.no412Etag = true;
    fake.beforePut = (guid, n) => {
      if (n === 1) fake.edit(guid, { title: "changed" });
    };
    const r = await callTool(client(), "resolve", { topic: T_MINE }, ctx());
    assert.equal(!r.ok && r.kind, "bad_response");
    assert.match(!r.ok ? r.error : "", /412 but sent no usable ETag/);
    assert.equal(puts().length, 1);
  });

  test("a server without ETags (another BCF server) gets the PUT without If-Match, and that is warned", async () => {
    fake.noEtags = true;
    logs.length = 0;
    const r = await callTool(client(), "resolve", { topic: T_MINE }, ctx());
    assert.ok(r.ok, JSON.stringify(r));
    assert.deepEqual(puts().map((q) => q.ifMatch), [undefined]);
    assert.ok(logs.some((l) => /without an ETag; its PUT is sent without If-Match/.test(l)), logs.join("\n"));
  });

  test("If-Match is checked before it is sent: a PUT only, one entity tag, no header splitting", async () => {
    const t = new DirectTransport(fake.url, TOKEN, fetch, 2000);
    const tp = `/projects/P0003/topics/${T_MINE}`;
    for (const bad of ['"a"\r\nX-Evil: 1', "abc", '"a", "b"', "*", `"${"x".repeat(201)}"`]) {
      await assert.rejects(t.request("PUT", tp, { title: "x" }, { ifMatch: bad }), (e: unknown) => e instanceof BcfError && e.kind === "bad_input", JSON.stringify(bad));
    }
    await assert.rejects(t.request("GET", tp, undefined, { ifMatch: '"a"' }), (e: unknown) => e instanceof BcfError && e.kind === "bad_input");
    assert.equal(fake.requests.length, 0, "nothing refused reached the server");
  });

  // ── The fake replays the contract's captured fixtures ──

  describe("captured fixtures (bcf-api, TESTING.md layer 2)", () => {
    const captured = (over: Partial<ToolContext> = {}): ToolContext => ({ project: project(CAPTURED.project), tempDir: tmp, ...over });

    beforeEach(async () => {
      if (fake) await fake.close();
      fake = await startFakeBcf({ captured: true });
    });

    test("the fake serves the captured bodies unchanged, with an ETag on the single topic only", async () => {
      const t = new DirectTransport(fake.url, TOKEN, fetch, 2000);
      const get = async (p: string) => {
        const res = await t.request("GET", p);
        return { body: JSON.parse(res.body.toString("utf-8")) as unknown, etag: res.etag };
      };
      const tp = `/projects/${CAPTURED.project}/topics`;
      const one = await get(`${tp}/${CAPTURED.open}`);
      assert.deepEqual(one.body, fixture("topic-open.json"));
      assert.match(one.etag ?? "", /^"[^"]+"$/);
      const list = await get(`${tp}?$top=100&$skip=0`);
      assert.deepEqual(list.body, fixture("topics-list.json"));
      assert.equal(list.etag, null);
      assert.deepEqual((await get(`${tp}/${CAPTURED.resolved}`)).body, fixture("topic-resolved.json"));
      assert.deepEqual((await get(`${tp}/${CAPTURED.resolved}/comments`)).body, fixture("comments-list.json"));
      assert.deepEqual((await get(`${tp}/${CAPTURED.open}/viewpoints`)).body, fixture("viewpoints-list.json"));
      assert.deepEqual((await get(`${tp}/${CAPTURED.open}/viewpoints/${CAPTURED.viewpoint}/selection`)).body, fixture("selection.json"));
      assert.deepEqual((await get("/current-user")).body, fixture("current-user.json"));
    });

    test("the tools read the captured topics: list, and get_issue with its viewpoint and selection", async () => {
      const all = await callTool(client(), "list_issues", { assignedToMe: false, label: "", status: "Resolved" }, captured());
      assert.ok(all.ok, JSON.stringify(all));
      const want = fixture<Array<{ guid: string; topic_status: string }>>("topics-list.json").filter((t) => t.topic_status === "Resolved").map((t) => t.guid);
      assert.ok(want.length > 0);
      assert.deepEqual((all.value as { issues: Array<{ topic: string }> }).issues.map((i) => i.topic).sort(), want.sort());

      const d = await callTool(client(), "get_issue", { topic: CAPTURED.open }, captured());
      assert.ok(d.ok, JSON.stringify(d));
      const v = d.value as { title: string; status: string; viewpoints: Array<{ guid: string; camera: { kind: string } | null; selection: string[] }> };
      assert.equal(v.title, fixture<{ title: string }>("topic-open.json").title);
      assert.equal(v.status, "Open");
      assert.deepEqual(v.viewpoints.map((p) => [p.guid, p.camera?.kind, p.selection]), [[CAPTURED.viewpoint, "perspective", ["3EXAMPLE00000000000001"]]]);
    });

    test("resolve on the captured open topic: If-Match, a PUT body inside the contract's topicWrite, Resolved", async () => {
      const r = await callTool(client(), "resolve", { topic: CAPTURED.open, comment: "Bench placed ✓ ÆØÅ" }, captured());
      assert.ok(r.ok, JSON.stringify(r));
      assert.equal((r.value as { status: string }).status, "Resolved");
      const [comment] = commentPosts();
      const { allowed: commentFields } = writeFields("commentWrite");
      assert.deepEqual(Object.keys(comment.body as object).filter((k) => !commentFields.has(k)), [], "every comment field is a commentWrite field");
      const [put] = puts();
      assert.match(put.ifMatch ?? "", /^"[^"]+"$/);
      const body = put.body as Record<string, unknown>;
      const { allowed } = writeFields("topicWrite");
      assert.deepEqual(Object.keys(body).filter((k) => !allowed.has(k)), [], "every PUT field is a topicWrite field");
      // The captured status PUT is a whole-topic PUT: ours carries at least its fields.
      for (const k of Object.keys(fixture("topicwrite-status-in-progress.json"))) assert.ok(k in body, `${k} is in the PUT`);
      const open = fixture("topic-open.json");
      for (const k of ["title", "description", "topic_type", "labels", "assigned_to"]) assert.deepEqual(body[k], open[k], k);
      assert.equal(fake.topics.get(CAPTURED.open)!.topic_status, "Resolved");
    });

    test("the captured Resolved topic is left alone", async () => {
      const r = await callTool(client(), "resolve", { topic: CAPTURED.resolved }, captured());
      assert.ok(r.ok, JSON.stringify(r));
      assert.equal((r.value as { alreadyDone: boolean }).alreadyDone, true);
      assert.equal(puts().length, 0);
    });

    test("the vendored bcf-api fixtures match the contract", (t) => {
      const { dir, looked } = contractsDir();
      if (!dir) {
        t.skip(`no infrastructure/contracts checkout (looked in ${looked.join(", ")}; set GINNUNG_CONTRACTS_DIR); the vendored copy in ${VENDORED} is used as is`);
        return;
      }
      assert.deepEqual(driftFrom(dir), [], `the vendored fixtures drifted from ${dir}: run "npm run sync:bcf-fixtures"`);
    });
  });

  test("auth failure: an expired token says to mint a new one; silence (the tarpit) times out with the same advice", async () => {
    const expired = await callTool(client(EXPIRED), "list_issues", {}, ctx());
    assert.equal(!expired.ok && expired.kind, "auth");
    assert.match(!expired.ok ? expired.error : "", /token expired.*Mint a new client token/s);
    const silent = await callTool(client("tok-wrong", 300), "get_issue", { topic: T_MINE }, ctx());
    assert.equal(!silent.ok && silent.kind, "timeout");
    assert.match(!silent.ok ? silent.error : "", /missing or invalid token/);
  });

  test("404: an unknown topic or project is not found, with no write attempted", async () => {
    const r = await callTool(client(), "get_issue", { topic: "99999999-9999-4999-8999-999999999999" }, ctx());
    assert.equal(!r.ok && r.kind, "not_found");
    const p = await callTool(client(), "resolve", { project: "P0099", topic: T_MINE }, ctx({ allowOtherProjects: true }));
    assert.equal(!p.ok && p.kind, "not_found");
    assert.ok(!fake.requests.some((q) => q.method !== "GET"));
  });

  test("project scope from ginnung.json: default, refusal of another project, the override, and no descriptor", async () => {
    const other = await callTool(client(), "get_issue", { project: "P0009", topic: T_MINE }, ctx());
    assert.equal(other.ok, false);
    assert.match(!other.ok ? other.error : "", /This folder is project P0003.*P0009 is another project/);
    assert.equal(fake.requests.length, 0, "a refused project is never asked for");

    const same = await callTool(client(), "get_issue", { project: "P0003", topic: T_MINE }, ctx());
    assert.ok(same.ok);

    const overridden = await callTool(client(), "list_issues", { project: "P0003" }, ctx({ project: project("P0009"), allowOtherProjects: true }));
    assert.ok(overridden.ok, JSON.stringify(overridden));

    const none = await callTool(client(), "list_issues", {}, ctx({ project: null }));
    assert.equal(none.ok, false);
    assert.match(!none.ok ? none.error : "", /No ginnung\.json.*pass project explicitly/);
    const explicit = await callTool(client(), "list_issues", { project: "P0003" }, ctx({ project: null }));
    assert.ok(explicit.ok);

    const refused = await callTool(client(), "list_issues", { project: "P0003" }, ctx({ project: null, projectError: "schemaVersion 2 is not supported" }));
    assert.equal(refused.ok, false);
    assert.match(!refused.ok ? refused.error : "", /schemaVersion 2/);
  });

  test("ginnung.json: unknown schemaVersion, missing projectId and a bad bcf section are refused; old descriptors read", () => {
    const f = path.join(tmp, "ginnung.json");
    assert.throws(() => parseGinnungProject(JSON.stringify({ schemaVersion: 2, projectId: "P0003" }), f), /schemaVersion 2 is not supported/);
    assert.throws(() => parseGinnungProject(JSON.stringify({ schemaVersion: "1", projectId: "P0003" }), f), /schemaVersion "1"/);
    assert.throws(() => parseGinnungProject(JSON.stringify({ schemaVersion: 1 }), f), /projectId/);
    assert.throws(() => parseGinnungProject(JSON.stringify({ schemaVersion: 1, projectId: "P0003", bcf: { projectId: "P0003" } }), f), /bcf\.baseUrl/);
    assert.throws(() => parseGinnungProject(JSON.stringify({ schemaVersion: 1, projectId: "P0003", bcf: { baseUrl: "http://evil.example/bcf", projectId: "P0003" } }), f), /https/);
    assert.throws(() => parseGinnungProject("{nope", f), /not valid JSON/);
    // A descriptor from before the bcf section: the BCF project is the Ginnung project.
    const old = parseGinnungProject(JSON.stringify({ schemaVersion: 1, projectId: "P0001", title: "Harbour Pavilion", ifcSchema: "IFC4X3_ADD2", upstream: {} }), f);
    assert.deepEqual(old.bcf, { projectId: "P0001", baseUrl: null });
    assert.equal(old.name, "Harbour Pavilion");
  });

  test("two BCF servers are the same only with the same path case; host case does not matter", () => {
    assert.ok(sameBcfBase("https://API.example.com/bcf/2.1/", "https://api.example.com/bcf/2.1"));
    assert.ok(!sameBcfBase("https://api.example.com/TenantA/bcf/2.1", "https://api.example.com/tenanta/bcf/2.1"));
  });

  test("a write is never replayed on the standalone tier after the broker may have sent it", async () => {
    let second = 0;
    const spy: BcfTransport = {
      request: async () => {
        second++;
        return { status: 201, contentType: "application/json", body: Buffer.from("{}"), etag: null };
      },
    };
    const brokerFailed = (async () => new Response(JSON.stringify({ code: "transport", message: "upstream dropped" }), { status: 502 })) as typeof fetch;
    const viaBroker = new FallbackTransport([new BrokerTransport({ port: 1, secret: "s", pid: 0, apiBaseUrl: "" }, brokerFailed), spy]);
    await assert.rejects(viaBroker.request("POST", `/projects/P0003/topics/${T_MINE}/comments`, { comment: "x" }), (e: unknown) => e instanceof BcfError && e.kind === "server");
    assert.equal(second, 0);

    // A broker that is not running at all (connection refused) is certainly unsent: the next tier answers.
    const closed = await new Promise<number>((resolve) => {
      const srv = require("node:net").createServer();
      srv.listen(0, "127.0.0.1", () => {
        const port = srv.address().port;
        srv.close(() => resolve(port));
      });
    });
    const absent = new FallbackTransport([new BrokerTransport({ port: closed, secret: "s", pid: 0, apiBaseUrl: "" }), spy]);
    await absent.request("POST", `/projects/P0003/topics/${T_MINE}/comments`, { comment: "x" });
    assert.equal(second, 1);
  });

  test("MCP: a batch is answered as a batch; a request without an id runs nothing", async () => {
    const input = new PassThrough();
    const output = new PassThrough();
    let called = 0;
    const lines: string[] = [];
    output.on("data", (d) => lines.push(...String(d).split("\n").filter(Boolean)));
    const done = serveMcp(input, output, {
      name: "t",
      version: "0",
      tools: [{ name: "list_issues", description: "", inputSchema: {} }],
      callTool: async () => {
        called++;
        return { content: [{ type: "text", text: "ok" }] };
      },
      log: () => undefined,
    });
    input.write(JSON.stringify([{ jsonrpc: "2.0", id: 7, method: "ping" }, { jsonrpc: "2.0", method: "notifications/initialized" }]) + "\n");
    input.write(JSON.stringify({ jsonrpc: "2.0", method: "tools/call", params: { name: "list_issues", arguments: {} } }) + "\n");
    input.write(JSON.stringify({ jsonrpc: "2.0", method: "tools/list" }) + "\n");
    // Invalid members get -32600, alone or beside a valid request; a client's response is dropped.
    input.write("[1]\n");
    input.write(JSON.stringify([{ jsonrpc: "2.0", id: 8, method: "ping" }, { foo: 1 }]) + "\n");
    input.write(JSON.stringify({ jsonrpc: "2.0", id: 3, result: {} }) + "\n");
    input.end();
    await done;
    const invalid = { jsonrpc: "2.0", id: null, error: { code: -32600, message: "Invalid request" } };
    const got = lines.map((l) => JSON.stringify(JSON.parse(l))).sort();
    const want = [[{ jsonrpc: "2.0", id: 7, result: {} }], [invalid], [{ jsonrpc: "2.0", id: 8, result: {} }, invalid]].map((x) => JSON.stringify(x)).sort();
    assert.deepEqual(got, want);
    assert.equal(called, 0);
  });

  test("where the token goes is a user setting only: a workspace cannot redirect it", () => {
    const pkg = JSON.parse(fs.readFileSync(path.resolve(__dirname, "..", "package.json"), "utf-8"));
    const props = pkg.contributes.configuration.properties;
    for (const key of ["litestep.apiBaseUrl", "litestep.bcfBaseUrl", "litestep.bcfAllowOtherProjects"]) {
      assert.equal(props[key].scope, "application", key);
    }
  });

  test("the broker relays only the agent's routes", () => {
    const t = `/projects/P0003/topics/${T_MINE}`;
    for (const [m, p] of [["GET", "/current-user"], ["GET", `/projects/P0003/topics?$top=100&$skip=0`], ["GET", t], ["GET", `${t}/comments`], ["GET", `${t}/viewpoints`], ["GET", `${t}/viewpoints/${VP}/snapshot`], ["POST", `${t}/comments`], ["PUT", t]]) {
      assert.ok(isAllowedBcfRoute(m, p), `${m} ${p}`);
    }
    for (const [m, p] of [["constructor", "/current-user"], ["__proto__", "/current-user"], ["toString", "/current-user"], ["POST", "/projects/P0003/topics"], ["DELETE", t], ["POST", `${t}/viewpoints`], ["PUT", `${t}/files`], ["POST", "/projects/P0003/documents"], ["GET", "/projects"], ["GET", `${t}/../../x`], ["GET", `/projects/P0003/topics?$filter=x`], ["PUT", `${t}/comments`]]) {
      assert.ok(!isAllowedBcfRoute(m, p), `${m} ${p} must be refused`);
    }
  });

  describe("broker relay", () => {
    let broker: GitCredentialBroker;
    let token: string | undefined;
    let cfgDir: string;
    before(async () => {
      cfgDir = fs.mkdtempSync(path.join(os.tmpdir(), "bcf-broker-"));
      token = TOKEN;
      broker = new GitCredentialBroker({
        getClientToken: async () => token,
        getApiBaseUrl: () => "https://api.ginnung.tech",
        getBcfBaseUrl: () => fake.url,
        configDir: cfgDir,
      });
      await broker.start();
    });
    after(async () => {
      await broker.stop();
      fs.rmSync(cfgDir, { recursive: true, force: true });
    });

    const relay = (body: unknown, secret = broker.brokerFile!.secret) =>
      fetch(`http://127.0.0.1:${broker.brokerFile!.port}/bcf`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Broker-Secret": secret },
        body: JSON.stringify(body),
      });

    test("an allowed read is relayed with the token added by the broker", async () => {
      const res = await relay({ method: "GET", path: "/current-user" });
      assert.equal(res.status, 200);
      const data = (await res.json()) as { status: number; bodyBase64: string };
      assert.equal(data.status, 200);
      assert.equal(JSON.parse(Buffer.from(data.bodyBase64, "base64").toString()).id, ME);
      assert.equal(fake.requests.at(-1)?.auth, `Bearer ${TOKEN}`);
    });

    test("refused: other routes, a wrong secret, unknown fields, a project naming another BCF server, no token", async () => {
      const raw = (body: string) =>
        fetch(`http://127.0.0.1:${broker.brokerFile!.port}/bcf`, { method: "POST", headers: { "X-Broker-Secret": broker.brokerFile!.secret }, body });
      assert.equal((await raw("null")).status, 400);
      assert.equal((await raw("[1]")).status, 400);
      assert.equal((await relay({ method: "constructor", path: "/current-user" })).status, 403);
      assert.equal((await relay({ method: "__proto__", path: "/current-user" })).status, 403);
      assert.equal((await relay({ method: "POST", path: "/projects/P0003/topics", body: { title: "x" } })).status, 403);
      assert.equal((await relay({ method: "DELETE", path: `/projects/P0003/topics/${T_MINE}` })).status, 403);
      assert.equal((await relay({ method: "GET", path: "/current-user" }, "wrong")).status, 401);
      assert.equal((await relay({ method: "GET", path: "/current-user", extra: 1 })).status, 400);
      assert.equal((await relay({ method: "GET", path: "/current-user", body: {} })).status, 400);
      const untrusted = await relay({ method: "GET", path: "/current-user", baseUrl: "https://bcf.example.com/bcf/2.1" });
      assert.equal(untrusted.status, 403);
      assert.equal(((await untrusted.json()) as { code: string }).code, "untrusted_bcf_base_url");
      assert.equal(fake.requests.length, 0, "nothing refused reached the server");
      assert.equal((await relay({ method: "GET", path: "/current-user", baseUrl: fake.url })).status, 200);
      assert.equal(fake.requests.length, 1, "the permitted call did");
      token = undefined;
      try {
        const no = await relay({ method: "GET", path: "/current-user" });
        assert.equal(no.status, 401);
        assert.equal(((await no.json()) as { code: string }).code, "not_signed_in");
      } finally {
        token = TOKEN;
      }
      assert.equal(fake.requests.length, 1);
    });

    test("If-Match crosses the broker on a topic PUT and the ETag comes back; on anything else, or malformed, it is refused", async () => {
      const tp = `/projects/P0003/topics/${T_MINE}`;
      const read = (await (await relay({ method: "GET", path: tp })).json()) as { status: number; etag?: string };
      assert.equal(read.status, 200);
      assert.equal(read.etag, fake.etag(T_MINE));
      const stale = (await (await relay({ method: "PUT", path: tp, body: { title: "x" }, ifMatch: '"stale"' })).json()) as { status: number; etag?: string };
      assert.equal(stale.status, 412);
      assert.equal(stale.etag, fake.etag(T_MINE), "the 412's ETag is relayed");
      assert.equal(fake.requests.at(-1)?.ifMatch, '"stale"');
      const n = fake.requests.length;
      for (const bad of [
        { method: "GET", path: tp, ifMatch: read.etag },
        { method: "POST", path: `${tp}/comments`, body: { comment: "x" }, ifMatch: read.etag },
        { method: "PUT", path: tp, body: { title: "x" }, ifMatch: '"a"\r\nX-Evil: 1' },
        { method: "PUT", path: tp, body: { title: "x" }, ifMatch: 7 },
        { method: "PUT", path: tp, body: { title: "x" }, ifMatch: "*" },
      ]) {
        const res = await relay(bad);
        assert.equal(res.status, 400, JSON.stringify(bad));
        assert.equal(((await res.json()) as { code: string }).code, "bad_request");
      }
      assert.equal(fake.requests.length, n, "nothing refused reached the server");
      const ok = (await (await relay({ method: "PUT", path: tp, body: { title: "x", topic_status: "Resolved" }, ifMatch: read.etag })).json()) as { status: number; etag?: string };
      assert.equal(ok.status, 200);
      assert.equal(ok.etag, fake.etag(T_MINE));
    });

    test("a bad standalone BCF URL does not stop a working broker", async () => {
      const saved = process.env.GINNUNG_CONFIG_DIR;
      process.env.GINNUNG_CONFIG_DIR = cfgDir;
      try {
        const t = resolveTransport(null, { GINNUNG_CLIENT_TOKEN: "other", GINNUNG_BCF_BASE_URL: "http://evil.example/bcf/2.1" });
        assert.equal((await new BcfClient(t).currentUser()).id, ME);
      } finally {
        if (saved === undefined) delete process.env.GINNUNG_CONFIG_DIR;
        else process.env.GINNUNG_CONFIG_DIR = saved;
      }
    });

    test("the stdio MCP server through the broker: no token in its environment, none in any output", async () => {
      const dir = fs.mkdtempSync(path.join(tmp, "clone-"));
      fs.writeFileSync(path.join(dir, "ginnung.json"), JSON.stringify({ schemaVersion: 1, projectId: "P0003", bcf: { baseUrl: fake.url, projectId: "P0003" } }));
      const out = await runMcp(dir, { GINNUNG_CONFIG_DIR: cfgDir }, [
        ["list_issues", {}],
        ["get_issue", { topic: T_MINE }],
        ["resolve", { topic: T_MINE, comment: "Done" }],
      ]);
      assert.deepEqual(out.results.map((r) => r.isError ?? false), [false, false, false], JSON.stringify(out.results));
      assert.match(out.results[0].content[0].text, new RegExp(T_MINE));
      assert.equal(fake.topics.get(T_MINE)?.topic_status, "Resolved");
      const put = fake.requests.filter((q) => q.method === "PUT");
      assert.equal(put.length, 1);
      assert.match(put[0].ifMatch ?? "", /^"[^"]+"$/, "If-Match crossed the broker");
      assertNoToken(out.stdout + out.stderr, "the MCP server's output");
      assertNoToken(logs.join("\n"), "the broker's log");
    });
  });

  test("the stdio MCP server, standalone token: tools/list, the tools, a refused project base URL, and no token in any output", async () => {
    const dir = fs.mkdtempSync(path.join(tmp, "clone-"));
    const cfg = fs.mkdtempSync(path.join(tmp, "cfg-"));
    fs.writeFileSync(path.join(dir, "ginnung.json"), JSON.stringify({ schemaVersion: 1, projectId: "P0003" }));
    const env = { GINNUNG_CONFIG_DIR: cfg, GINNUNG_CLIENT_TOKEN: TOKEN, GINNUNG_BCF_BASE_URL: fake.url };
    const out = await runMcp(dir, env, [
      ["list_issues", {}],
      ["comment", { topic: T_MINE, text: "On it" }],
      ["get_issue", { project: "P0009", topic: T_MINE }],
    ]);
    assert.deepEqual(out.tools, ["list_issues", "get_issue", "comment", "resolve"]);
    assert.deepEqual(out.results.map((r) => r.isError ?? false), [false, false, true]);
    assert.match(out.results[2].content[0].text, /another project/);
    assertNoToken(out.stdout + out.stderr, "the MCP server's output");

    // A clone whose ginnung.json names another BCF server: every call is refused, nothing is sent there.
    fs.writeFileSync(path.join(dir, "ginnung.json"), JSON.stringify({ schemaVersion: 1, projectId: "P0003", bcf: { baseUrl: "https://bcf.example.com/bcf/2.1", projectId: "P0003" } }));
    const before = fake.requests.length;
    const refused = await runMcp(dir, env, [["list_issues", {}]]);
    assert.equal(refused.results[0].isError, true);
    assert.match(refused.results[0].content[0].text, /token is not sent to a server a repository names/);
    assert.equal(fake.requests.length, before);

    // An unknown schemaVersion: refused, with the reason.
    fs.writeFileSync(path.join(dir, "ginnung.json"), JSON.stringify({ schemaVersion: 7, projectId: "P0003" }));
    const v7 = await runMcp(dir, env, [["list_issues", { project: "P0003" }]]);
    assert.equal(v7.results[0].isError, true);
    assert.match(v7.results[0].content[0].text, /schemaVersion 7/);
    assertNoToken(refused.stdout + refused.stderr + v7.stdout + v7.stderr, "the MCP server's output");
  });
});

interface McpRun {
  tools: string[];
  results: Array<{ isError?: boolean; content: Array<{ text: string }> }>;
  stdout: string;
  stderr: string;
}

/** Start the bundled server in `cwd`, initialize, list tools, call each, and close stdin. */
function runMcp(cwd: string, env: Record<string, string>, calls: Array<[string, unknown]>): Promise<McpRun> {
  return new Promise((resolve, reject) => {
    const clean: NodeJS.ProcessEnv = { ...process.env };
    for (const k of ["GINNUNG_CLIENT_TOKEN", "GINNUNG_API_BASE_URL", "GINNUNG_BCF_BASE_URL", "GINNUNG_PROJECT_DIR", "GINNUNG_BCF_ANY_PROJECT"]) delete clean[k];
    const child = spawn(process.execPath, [MCP], { cwd, env: { ...clean, ...env }, stdio: ["pipe", "pipe", "pipe"] });
    let stdout = "";
    let stderr = "";
    const byId = new Map<number, Record<string, unknown>>();
    child.stderr.on("data", (d) => (stderr += d));
    const timer = setTimeout(() => {
      child.kill();
      reject(new Error(`MCP server timed out; stderr: ${stderr}`));
    }, 15000);
    const send = (m: unknown) => child.stdin.write(JSON.stringify(m) + "\n");
    let nextCall = 0;
    const callNext = () => {
      if (nextCall >= calls.length) {
        child.stdin.end();
        return;
      }
      const [name, args] = calls[nextCall];
      send({ jsonrpc: "2.0", id: 100 + nextCall, method: "tools/call", params: { name, arguments: args } });
      nextCall++;
    };
    readline.createInterface({ input: child.stdout }).on("line", (line) => {
      stdout += line + "\n";
      const msg = JSON.parse(line) as { id: number };
      byId.set(msg.id, msg as Record<string, unknown>);
      if (msg.id === 1) {
        send({ jsonrpc: "2.0", method: "notifications/initialized" });
        send({ jsonrpc: "2.0", id: 2, method: "tools/list" });
      } else if (msg.id >= 2) {
        callNext();
      }
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      if (code !== 0) return reject(new Error(`MCP server exited ${code}; stderr: ${stderr}`));
      const missing = [1, 2, ...calls.map((_, i) => 100 + i)].filter((id) => !byId.has(id));
      if (missing.length) return reject(new Error(`no answer to ${missing.join(", ")}; stderr: ${stderr}`));
      const init = byId.get(1) as { result?: { protocolVersion?: string } } | undefined;
      if (init?.result?.protocolVersion !== "2025-06-18") return reject(new Error(`bad initialize: ${JSON.stringify(init)}`));
      const tools = ((byId.get(2) as { result: { tools: Array<{ name: string }> } }).result.tools ?? []).map((t) => t.name);
      const results = calls.map((_, i) => (byId.get(100 + i) as { result: McpRun["results"][number] }).result);
      resolve({ tools, results, stdout, stderr });
    });
    send({ jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2025-06-18", capabilities: {}, clientInfo: { name: "test", version: "0" } } });
  });
}
