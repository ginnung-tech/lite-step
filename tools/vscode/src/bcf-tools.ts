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
      "Mark an issue Resolved once the change is committed and pushed. An optional comment (what was done) is posted first; if it fails, the issue is not resolved.",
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

export async function listIssues(client: BcfClient, raw: unknown, ctx: ToolContext): Promise<ListIssuesResult> {
  const a = args(raw, ["project", "assignedToMe", "label", "status"]);
  const project = scopedProject(ctx, a.project);
  const assignedToMe = bool(a, "assignedToMe", true);
  if (a.label !== undefined && typeof a.label !== "string") throw new BcfError("bad_input", "label must be a string.");
  const label = a.label === undefined ? LOCAL_AGENT_LABEL : (a.label as string) === "" ? null : (a.label as string);
  const statusRaw = a.status === undefined ? "Open" : a.status;
  if (typeof statusRaw !== "string" || !(BCF_STATUSES as readonly string[]).includes(statusRaw)) {
    throw new BcfError("bad_input", `status must be one of ${BCF_STATUSES.join(", ")}.`);
  }
  const status = statusRaw as BcfStatus;
  const me = assignedToMe ? (await client.currentUser()).id : null;

  const listed = await client.topics(project);
  const result: ListIssuesResult = {
    filter: { project, assignedToMe, assignedTo: me, label, status },
    issues: [],
    truncated: listed.truncated,
  };
  for (const t of listed.topics) {
    if (t.topic_status !== status) continue;
    if (label !== null && !t.labels.includes(label)) continue;
    if (me !== null && (t.assigned_to ?? "").trim().toLowerCase() !== me.trim().toLowerCase()) continue;
    result.issues.push(listItem(project, t));
  }
  return result;
}

/** Where a snapshot is saved: one folder per topic under the OS temp dir. */
export function snapshotDir(baseDir: string, topic: string): string {
  return path.join(baseDir, "ginnung-bcf", validateBcfGuid(topic));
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
  for (const vp of vps) {
    const camera = vp.perspective_camera
      ? { kind: "perspective" as const, ...vp.perspective_camera }
      : vp.orthogonal_camera
        ? { kind: "orthogonal" as const, ...vp.orthogonal_camera }
        : null;
    const out: IssueViewpoint = { guid: vp.guid, camera, selection: [], snapshotPath: null };
    out.selection = await client.selection(project, topic, vp.guid);
    if (vp.hasSnapshot === false) {
      out.snapshotNote = "none";
    } else {
      try {
        const snap = await client.snapshot(project, topic, vp.guid);
        if (snap) {
          const dir = snapshotDir(tempDir, topic);
          fs.mkdirSync(dir, { recursive: true });
          const file = path.join(dir, `${validateBcfGuid(vp.guid, "viewpoint")}.${snap.kind}`);
          fs.writeFileSync(file, snap.bytes);
          out.snapshotPath = file;
        } else {
          out.snapshotNote = "none";
        }
      } catch (err) {
        // The rest of the issue is still useful; say loudly what is missing.
        out.snapshotNote = `snapshot could not be read: ${err instanceof Error ? err.message : String(err)}`;
      }
    }
    viewpoints.push(out);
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

  const current = await client.topic(project, topic);
  // The comment goes first: a failed comment throws here and nothing is resolved.
  const commentGuid = note ? (await client.postComment(project, topic, note)).guid : null;
  if (current.topic_status === "Resolved" || current.topic_status === "Closed") {
    // A person resolved or closed it meanwhile: leave the status alone, and say so.
    return { project, topic, status: current.topic_status, comment: commentGuid, alreadyDone: true };
  }
  const updated = await client.setStatus(project, topic, "Resolved");
  return { project, topic, status: updated.topic_status, comment: commentGuid };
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
export function agentPrompt(project: string, topic: string): string {
  return `Resolve Ginnung issue ${topic} in ${project}`;
}

/** A readable summary of an issue (the extension opens it as a Markdown document). */
export function issueMarkdown(d: IssueDetail): string {
  const lines: string[] = [];
  lines.push(`# ${d.title}`, "");
  lines.push(`- Project: \`${d.project}\``);
  lines.push(`- Topic: \`${d.topic}\``);
  lines.push(`- Status: ${d.status ?? "unknown"} · Type: ${d.type ?? "unknown"}`);
  lines.push(`- Labels: ${d.labels.length ? d.labels.join(", ") : "none"}`);
  lines.push(`- Assigned to: ${d.assigned_to ?? "nobody"}`);
  lines.push("", "## Description", "", d.description?.trim() || "_No description._");
  lines.push("", `## Comments (${d.comments.length})`, "");
  for (const c of d.comments) {
    lines.push(`- **${c.author ?? "unknown"}** ${c.date ?? ""}: ${c.comment.replace(/\r?\n/g, " ")}`);
  }
  lines.push("", `## Viewpoints (${d.viewpoints.length})`, "");
  for (const v of d.viewpoints) {
    lines.push(`- \`${v.guid}\`: ${v.camera ? `${v.camera.kind} camera` : "no camera"}, ${v.selection.length} selected element(s)`);
    if (v.snapshotPath) lines.push(`  - Snapshot: [${path.basename(v.snapshotPath)}](${encodeURI(pathToFileUri(v.snapshotPath))})`);
    else if (v.snapshotNote && v.snapshotNote !== "none") lines.push(`  - Snapshot: ${v.snapshotNote}`);
    if (v.selection.length) lines.push(`  - Selection: ${v.selection.map((g) => `\`${g}\``).join(", ")}`);
  }
  lines.push("", "## For your agent", "", "```text", agentPrompt(d.project, d.topic), "```", "");
  return lines.join("\n");
}

function pathToFileUri(p: string): string {
  const forward = p.replace(/\\/g, "/");
  return forward.startsWith("/") ? `file://${forward}` : `file:///${forward}`;
}
