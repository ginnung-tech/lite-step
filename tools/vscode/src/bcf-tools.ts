/**
 * The local agent's BCF tools: `list_issues`, `get_issue`, `comment`, `resolve`.
 *
 * Design: ARCHITECTURE §5m "Submit, and who resolves". A topic the user
 * submitted with resolver `Local IDE` is Open, assigned to them, labelled
 * `Local agent`. The agent pulls it here, works in the local clone, then
 * comments and resolves. The only writes are a comment and status Resolved.
 *
 * Pure Node; the MCP server (`bcf-mcp.ts`) and the extension's issue summary
 * both call these.
 */

import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import {
  BCF_STATUSES,
  BcfClient,
  BcfError,
  LOCAL_AGENT_LABEL,
  type BcfStatus,
  type BcfTopic,
  type BcfViewpoint,
  isDone,
  sameStatus,
  validateBcfGuid,
  validateBcfProject,
} from "./bcf-client";
import { type GinnungProject, isSameProject } from "./ginnung-project";

/**
 * Which project the tools work on (contract `git-workspace`, `ginnung.json`).
 * - `project`: the open folder's descriptor, or null when it has none.
 * - `projectError`: the descriptor exists but was refused; every tool says why.
 * - `allowOtherProjects`: the user's override (setting / `GINNUNG_BCF_ANY_PROJECT=1`)
 *   to name another project than the folder's.
 */
export interface ToolContext {
  project: GinnungProject | null;
  projectError?: string;
  allowOtherProjects?: boolean;
  tempDir?: string;
}

/** The project a call works on: the folder's by default, another only with the override. */
export function scopedProject(ctx: ToolContext, given: unknown): string {
  if (ctx.projectError) {
    throw new BcfError("bad_input", `The project descriptor was refused: ${ctx.projectError}`);
  }
  if (given === undefined) {
    if (!ctx.project) {
      throw new BcfError(
        "bad_input",
        'No ginnung.json in this folder, so the project is unknown: pass project explicitly (e.g. "P0003"), or start the agent in the project\'s clone.'
      );
    }
    return ctx.project.bcf.projectId;
  }
  const p = validateBcfProject(given);
  if (ctx.project && !isSameProject(ctx.project, p) && !ctx.allowOtherProjects) {
    throw new BcfError(
      "bad_input",
      `This folder is project ${ctx.project.bcf.projectId} (ginnung.json); ${p} is another project. Work on it from its own clone, or allow other projects in the settings (litestep.bcfAllowOtherProjects / GINNUNG_BCF_ANY_PROJECT=1).`
    );
  }
  return ctx.project && isSameProject(ctx.project, p) ? ctx.project.bcf.projectId : p;
}

export interface ToolDefinition {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
}

const PROJECT = {
  type: "string",
  pattern: "^[A-Za-z0-9][A-Za-z0-9._~-]{0,127}$",
  description: "BCF project id, e.g. P0003. Defaults to the open folder's project (ginnung.json); required when there is none.",
};
const TOPIC = { type: "string", pattern: "^[0-9a-fA-F-]{36}$", description: "Topic guid (UUID)" };

export const COMMENT_MAX_CHARS = 10_000;

/** The MCP server name agents register the tools under. */
export const MCP_SERVER_NAME = "ginnung-bcf";

export const TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  {
    name: "list_issues",
    description:
      "List modelling issues (BCF topics) waiting for this local agent in this folder's project. By default: status Open, assigned to me, label 'Local agent'.",
    inputSchema: {
      type: "object",
      properties: {
        project: PROJECT,
        assignedToMe: { type: "boolean", default: true, description: "Only topics assigned to the signed-in user" },
        label: { type: "string", default: LOCAL_AGENT_LABEL, description: "Only topics with this label; empty string for any label" },
        status: { type: "string", enum: [...BCF_STATUSES], default: "Open" },
      },
      additionalProperties: false,
    },
  },
  {
    name: "get_issue",
    description:
      "Read one issue: title, description, comments, and its viewpoints (camera, selected IFC GlobalIds, and the snapshot saved to a local PNG path you can open).",
    inputSchema: {
      type: "object",
      properties: { project: PROJECT, topic: TOPIC },
      required: ["topic"],
      additionalProperties: false,
    },
  },
  {
    name: "comment",
    description: "Add a comment to an issue: what you changed, the commit, or a question for the person.",
    inputSchema: {
      type: "object",
      properties: { project: PROJECT, topic: TOPIC, text: { type: "string", minLength: 1, maxLength: COMMENT_MAX_CHARS } },
      required: ["topic", "text"],
      additionalProperties: false,
    },
  },
  {
    name: "resolve",
    description:
      "Mark an issue Resolved once the change is committed and pushed. An optional comment (what was done) is posted first; if it fails, the issue is not resolved. If someone else resolved or closed it meanwhile, its status is not changed (alreadyDone; a comment you gave is still posted). If it was edited meanwhile, the status write is retried once from the current topic; a second edit in that window is reported as a conflict: call resolve again without the comment.",
    inputSchema: {
      type: "object",
      properties: { project: PROJECT, topic: TOPIC, comment: { type: "string", minLength: 1, maxLength: COMMENT_MAX_CHARS } },
      required: ["topic"],
      additionalProperties: false,
    },
  },
];

// ── Strict arguments: an unknown key or a wrong type is refused ─────────

type Args = Record<string, unknown>;

function args(raw: unknown, allowed: readonly string[]): Args {
  if (raw === undefined || raw === null) return {};
  if (typeof raw !== "object" || Array.isArray(raw)) {
    throw new BcfError("bad_input", "Arguments must be an object.");
  }
  for (const key of Object.keys(raw)) {
    if (!allowed.includes(key)) {
      throw new BcfError("bad_input", `Unknown argument ${JSON.stringify(key)}; expected ${allowed.join(", ")}.`);
    }
  }
  return raw as Args;
}

function bool(a: Args, key: string, dflt: boolean): boolean {
  const v = a[key];
  if (v === undefined) return dflt;
  if (typeof v !== "boolean") throw new BcfError("bad_input", `${key} must be true or false.`);
  return v;
}

function text(a: Args, key: string, required: boolean): string | undefined {
  const v = a[key];
  if (v === undefined) {
    if (required) throw new BcfError("bad_input", `${key} is required.`);
    return undefined;
  }
  if (typeof v !== "string") throw new BcfError("bad_input", `${key} must be a string.`);
  const t = v.trim();
  if (!t) throw new BcfError("bad_input", `${key} must not be empty.`);
  if (t.length > COMMENT_MAX_CHARS) throw new BcfError("bad_input", `${key} is ${t.length} characters; at most ${COMMENT_MAX_CHARS}.`);
  return t;
}

// ── Results ─────────────────────────────────────────────────────────────

export interface IssueListItem {
  project: string;
  topic: string;
  title: string;
  status: string | null;
  type: string | null;
  labels: string[];
  assigned_to: string | null;
  modified_date: string | null;
}

export interface ListIssuesResult {
  filter: { project: string; assignedToMe: boolean; assignedTo: string | null; label: string | null; status: BcfStatus };
  issues: IssueListItem[];
  /** True when the project had more topics than one listing reads. */
  truncated: boolean;
}

export interface IssueViewpoint {
  guid: string;
  camera: { kind: "perspective" | "orthogonal"; [k: string]: unknown } | null;
  selection: string[];
  /** Set when the selection could not be read (then `selection` is empty because unknown, not because none). */
  selectionNote?: string;
  snapshotPath: string | null;
  /** Why there is no snapshot path: "none" (the viewpoint has none) or the failure. */
  snapshotNote?: string;
}

export interface IssueDetail {
  project: string;
  topic: string;
  title: string;
  description: string | null;
  status: string | null;
  type: string | null;
  labels: string[];
  assigned_to: string | null;
  creation_author: string | null;
  creation_date: string | null;
  modified_date: string | null;
  comments: Array<{ guid: string; date: string | null; author: string | null; comment: string; viewpoint_guid: string | null }>;
  viewpoints: IssueViewpoint[];
}

function listItem(project: string, t: BcfTopic): IssueListItem {
  return {
    project,
    topic: t.guid,
    title: t.title,
    status: t.topic_status,
    type: t.topic_type,
    labels: t.labels,
    assigned_to: t.assigned_to,
    modified_date: t.modified_date,
  };
}

/** `label`: the Local agent label by default; "" for any label. */
function labelFilter(a: Args): string | null {
  if (a.label === undefined) return LOCAL_AGENT_LABEL;
  if (typeof a.label !== "string") throw new BcfError("bad_input", "label must be a string.");
  return a.label === "" ? null : a.label;
}

function statusFilter(a: Args): BcfStatus {
  const raw = a.status === undefined ? "Open" : a.status;
  if (typeof raw !== "string" || !(BCF_STATUSES as readonly string[]).includes(raw)) {
    throw new BcfError("bad_input", `status must be one of ${BCF_STATUSES.join(", ")}.`);
  }
  return raw as BcfStatus;
}

export async function listIssues(client: BcfClient, raw: unknown, ctx: ToolContext): Promise<ListIssuesResult> {
  const a = args(raw, ["project", "assignedToMe", "label", "status"]);
  const project = scopedProject(ctx, a.project);
  const assignedToMe = bool(a, "assignedToMe", true);
  const label = labelFilter(a);
  const status = statusFilter(a);
  const me = assignedToMe ? (await client.currentUser()).id : null;

  const listed = await client.topics(project);
  const result: ListIssuesResult = {
    filter: { project, assignedToMe, assignedTo: me, label, status },
    issues: [],
    truncated: listed.truncated,
  };
  for (const t of listed.topics) {
    if (!sameStatus(t.topic_status, status)) continue;
    if (label !== null && !t.labels.includes(label)) continue;
    if (me !== null && (t.assigned_to ?? "").trim().toLowerCase() !== me.trim().toLowerCase()) continue;
    result.issues.push(listItem(project, t));
  }
  return result;
}

function cameraOf(vp: BcfViewpoint): IssueViewpoint["camera"] {
  if (vp.perspective_camera) return { kind: "perspective", ...vp.perspective_camera };
  if (vp.orthogonal_camera) return { kind: "orthogonal", ...vp.orthogonal_camera };
  return null;
}

/** Save a viewpoint's snapshot; the path, or why there is none ("none", or the failure). */
async function saveSnapshot(
  client: BcfClient,
  project: string,
  topic: string,
  vp: BcfViewpoint,
  dir: () => string
): Promise<{ path: string } | { note: string }> {
  if (vp.hasSnapshot === false) return { note: "none" };
  try {
    const snap = await client.snapshot(project, topic, vp.guid);
    if (!snap) return { note: "none" };
    const file = path.join(dir(), `${validateBcfGuid(vp.guid, "viewpoint")}.${snap.kind}`);
    fs.writeFileSync(file, snap.bytes);
    return { path: file };
  } catch (err) {
    // The rest of the issue is still useful; say loudly what is missing.
    return { note: `snapshot could not be read: ${err instanceof Error ? err.message : String(err)}` };
  }
}

async function readViewpoint(client: BcfClient, project: string, topic: string, vp: BcfViewpoint, dir: () => string): Promise<IssueViewpoint> {
  const out: IssueViewpoint = { guid: vp.guid, camera: cameraOf(vp), selection: [], snapshotPath: null };
  try {
    out.selection = await client.selection(project, topic, vp.guid);
  } catch (err) {
    // A failed lookup is not an empty selection: say so, and keep the rest of the issue.
    out.selectionNote = `selection could not be read: ${err instanceof Error ? err.message : String(err)}`;
  }
  const snap = await saveSnapshot(client, project, topic, vp, dir);
  if ("path" in snap) out.snapshotPath = snap.path;
  else out.snapshotNote = snap.note;
  return out;
}

export async function getIssue(client: BcfClient, raw: unknown, ctx: ToolContext): Promise<IssueDetail> {
  const tempDir = ctx.tempDir ?? os.tmpdir();
  const a = args(raw, ["project", "topic"]);
  const project = scopedProject(ctx, a.project);
  const topic = validateBcfGuid(a.topic);

  const t = await client.topic(project, topic);
  const comments = await client.comments(project, topic);
  const vps = await client.viewpoints(project, topic);

  const viewpoints: IssueViewpoint[] = [];
  // One private folder per call (mkdtemp: unique, owner-only), made on the first snapshot:
  // a path an earlier result returned is never overwritten by another project's image.
  let snapshotDir: string | null = null;
  const dir = () => (snapshotDir ??= fs.mkdtempSync(path.join(tempDir, `ginnung-bcf-${topic.slice(0, 8)}-`)));
  // One viewpoint at a time: a topic has a handful, and the server is spared a burst.
  for (const vp of vps) {
    viewpoints.push(await readViewpoint(client, project, topic, vp, dir));
  }

  return {
    project,
    topic: t.guid,
    title: t.title,
    description: t.description,
    status: t.topic_status,
    type: t.topic_type,
    labels: t.labels,
    assigned_to: t.assigned_to,
    creation_author: t.creation_author,
    creation_date: t.creation_date,
    modified_date: t.modified_date,
    comments: comments.map((c) => ({ guid: c.guid, date: c.date, author: c.author, comment: c.comment, viewpoint_guid: c.viewpoint_guid })),
    viewpoints,
  };
}

export async function addComment(client: BcfClient, raw: unknown, ctx: ToolContext): Promise<{ project: string; topic: string; comment: string }> {
  const a = args(raw, ["project", "topic", "text"]);
  const project = scopedProject(ctx, a.project);
  const topic = validateBcfGuid(a.topic);
  const body = text(a, "text", true) as string;
  const c = await client.postComment(project, topic, body);
  return { project, topic, comment: c.guid };
}

export async function resolveIssue(
  client: BcfClient,
  raw: unknown,
  ctx: ToolContext
): Promise<{ project: string; topic: string; status: string | null; comment: string | null; alreadyDone?: boolean }> {
  const a = args(raw, ["project", "topic", "comment"]);
  const project = scopedProject(ctx, a.project);
  const topic = validateBcfGuid(a.topic);
  const note = text(a, "comment", false);

  // The comment goes first: a failed comment throws here and nothing is resolved.
  const commentGuid = note ? (await client.postComment(project, topic, note)).guid : null;
  let result: Awaited<ReturnType<BcfClient["setStatus"]>>;
  try {
    result = await client.setStatus(project, topic, "Resolved");
  } catch (err) {
    if (!commentGuid || !(err instanceof BcfError)) throw err;
    // Say the comment landed, so a retry does not post it twice.
    throw new BcfError(
      err.kind,
      `The comment was posted (${commentGuid}), but the status was not changed: ${err.message} Call resolve again without a comment.`,
      err.status
    );
  }
  // A person resolved or closed it meanwhile: its status is left alone, and the result says so.
  return result.changed
    ? { project, topic, status: result.topic.topic_status, comment: commentGuid }
    : { project, topic, status: result.topic.topic_status, comment: commentGuid, alreadyDone: true };
}

export type ToolResult = { ok: true; value: unknown } | { ok: false; error: string; kind: string };

/** Run one tool by name. Errors are results, never throws: the agent reads them. */
export async function callTool(client: BcfClient, name: string, raw: unknown, ctx: ToolContext): Promise<ToolResult> {
  try {
    switch (name) {
      case "list_issues":
        return { ok: true, value: await listIssues(client, raw, ctx) };
      case "get_issue":
        return { ok: true, value: await getIssue(client, raw, ctx) };
      case "comment":
        return { ok: true, value: await addComment(client, raw, ctx) };
      case "resolve":
        return { ok: true, value: await resolveIssue(client, raw, ctx) };
      default:
        return { ok: false, kind: "bad_input", error: `Unknown tool ${JSON.stringify(name)}.` };
    }
  } catch (err) {
    if (err instanceof BcfError) return { ok: false, kind: err.kind, error: err.message };
    return { ok: false, kind: "internal", error: err instanceof Error ? err.message : String(err) };
  }
}

/** The prompt a person pastes into their agent for one issue. */
/**
 * The short guide every agent gets when it connects (MCP `instructions`): how to resolve an issue, end to end.
 * Written from the canary (datum-source, 2026-12-09): a real agent given only "commit and push" spent 20 turns
 * finding out that a terminal clone pushes with `lite-step project push`, not `git push`.
 */
export const AGENT_GUIDE = [
  "Modelling issues (BCF topics) a person submitted for you, their own local agent, in the Ginnung project of this folder (ginnung.json). To resolve one:",
  "1. Read it. list_issues finds the open ones; get_issue gives the title, description, comments and viewpoints. Open the viewpoint's snapshot (a PNG path); its selection is the IFC GlobalIds of the elements the person picked.",
  "2. Change the model in this clone. The model is Lite-STEP Python under model/ (model/output.py builds it). Change only what the issue asks.",
  "3. Commit and push with `lite-step project push -m \"<what changed>\"` in the clone: it commits what changed and pushes to Ginnung with this computer's sign-in. A plain `git push` has no credentials unless VS Code linked the folder.",
  "4. Resolve it: resolve, with a comment saying what changed and naming the commit's short hash.",
  "If the issue is unclear or cannot be done, comment with your question and leave it Open. Never resolve an issue you did not change. Never print or copy a token.",
].join("\n");

export function agentPrompt(project: string, topic: string): string {
  return `Resolve Ginnung issue ${topic} in ${project}`;
}

/** A readable summary of an issue (the extension opens it as a Markdown document). */
export function issueMarkdown(d: IssueDetail): string {
  const code = (s: string) => "`" + s + "`";
  const labels = d.labels.length ? d.labels.join(", ") : "none";
  const lines: string[] = [
    `# ${d.title}`,
    "",
    `- Project: ${code(d.project)}`,
    `- Topic: ${code(d.topic)}`,
    `- Status: ${d.status ?? "unknown"} · Type: ${d.type ?? "unknown"}`,
    `- Labels: ${labels}`,
    `- Assigned to: ${d.assigned_to ?? "nobody"}`,
    "",
    "## Description",
    "",
    d.description?.trim() || "_No description._",
    "",
    `## Comments (${d.comments.length})`,
    "",
  ];
  for (const c of d.comments) {
    lines.push(`- **${c.author ?? "unknown"}** ${c.date ?? ""}: ${c.comment.replace(/\r?\n/g, " ")}`);
  }
  lines.push("", `## Viewpoints (${d.viewpoints.length})`, "");
  for (const v of d.viewpoints) {
    const camera = v.camera ? v.camera.kind + " camera" : "no camera";
    lines.push(`- ${code(v.guid)}: ${camera}, ${v.selection.length} selected element(s)`);
    if (v.snapshotPath) lines.push(`  - Snapshot: [${path.basename(v.snapshotPath)}](${encodeURI(pathToFileUri(v.snapshotPath))})`);
    else if (v.snapshotNote && v.snapshotNote !== "none") lines.push(`  - Snapshot: ${v.snapshotNote}`);
    if (v.selection.length) lines.push(`  - Selection: ${v.selection.map(code).join(", ")}`);
    if (v.selectionNote) lines.push(`  - Selection: ${v.selectionNote}`);
  }
  lines.push("", "## For your agent", "", "```text", agentPrompt(d.project, d.topic), "```", "");
  return lines.join("\n");
}

function pathToFileUri(p: string): string {
  const forward = p.replaceAll("\\", "/");
  return forward.startsWith("/") ? `file://${forward}` : `file:///${forward}`;
}
