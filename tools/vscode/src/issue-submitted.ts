/**
 * `issue.submitted` (contract `local-bridge`): the native app tells the IDE
 * that a topic was submitted for the user's own agent. A convenience nudge:
 * the extension shows it, opens a summary on request, and copies a prompt.
 * It never starts the agent.
 *
 * Pure Node: the server validates with `parseIssueSubmitted`, the extension
 * runs `handleIssueSubmitted` with VS Code's UI behind `IssueNudgeUi`.
 */

import { BCF_GUID_RE, BCF_PROJECT_RE, BcfClient, sameBcfBase } from "./bcf-client";
import { agentPrompt, getIssue, issueMarkdown } from "./bcf-tools";
import { type GinnungProject, isSameProject } from "./ginnung-project";
import { validateApiBaseUrl } from "./git-remote";

export interface IssueSubmitted {
  type: "issue.submitted";
  project: string;
  topic: string;
  bcfBaseUrl: string;
  title: string;
}

const FIELDS = ["type", "project", "topic", "bcfBaseUrl", "title"] as const;
const TITLE_MAX = 300;
const CONTROL_RE = /[\u0000-\u001f\u007f]/;

/**
 * Validate a frame strictly: exactly the contract's fields, each well formed.
 * Throws an Error naming the first problem; the caller refuses the frame.
 */
export function parseIssueSubmitted(data: unknown): IssueSubmitted {
  if (data === null || typeof data !== "object" || Array.isArray(data)) {
    throw new Error("issue.submitted must be a JSON object");
  }
  const o = data as Record<string, unknown>;
  for (const key of Object.keys(o)) {
    if (!(FIELDS as readonly string[]).includes(key)) {
      throw new Error(`issue.submitted has an unknown field ${JSON.stringify(key)}`);
    }
  }
  if (o.type !== "issue.submitted") throw new Error("type must be issue.submitted");
  if (typeof o.project !== "string" || !BCF_PROJECT_RE.test(o.project)) {
    throw new Error(`issue.submitted project ${JSON.stringify(o.project)} is malformed`);
  }
  if (typeof o.topic !== "string" || !BCF_GUID_RE.test(o.topic)) {
    throw new Error(`issue.submitted topic ${JSON.stringify(o.topic)} is not a guid`);
  }
  if (typeof o.bcfBaseUrl !== "string") throw new Error("issue.submitted bcfBaseUrl is missing");
  let base: string;
  try {
    base = validateApiBaseUrl(o.bcfBaseUrl);
  } catch (err) {
    throw new Error(`issue.submitted bcfBaseUrl: ${err instanceof Error ? err.message : String(err)}`);
  }
  if (typeof o.title !== "string" || !o.title.trim() || o.title.length > TITLE_MAX || CONTROL_RE.test(o.title)) {
    throw new Error(`issue.submitted title must be 1-${TITLE_MAX} characters without control characters`);
  }
  return { type: "issue.submitted", project: o.project, topic: o.topic.toLowerCase(), bcfBaseUrl: base, title: o.title.trim() };
}

export interface IssueNudgeUi {
  /** A notification with buttons; resolves to the button pressed, or undefined. */
  showInformation(message: string, ...actions: string[]): Promise<string | undefined>;
  openMarkdown(text: string): Promise<void>;
  copy(text: string): Promise<void>;
  warn(message: string): void;
}

export interface IssueNudgeDeps {
  /** The open workspace folders' descriptors (null where a folder has none, error where one was refused). */
  folders(): Array<{ project: GinnungProject | null; error?: string }>;
  configuredBcfBaseUrl(): string;
  /** A client with the user's token, or null when not signed in. */
  client(): Promise<BcfClient | null>;
  tempDir?: string;
}

export const OPEN_FOR_AGENT = "Open for agent";
export const SHOW_SUMMARY = "Show summary";

export type NudgeRoute = "this-project" | "other-project" | "no-project";

export interface NudgeOutcome {
  route: NudgeRoute;
  action: string | undefined;
  /** "fetched": the topic was read with the token; "message-only": it was not (and why is in the summary). */
  summary: "fetched" | "message-only" | null;
  promptCopied: boolean;
}

/** Which open folder, if any, the nudge belongs to. */
export function routeNudge(issue: IssueSubmitted, folders: Array<{ project: GinnungProject | null }>): NudgeRoute {
  const projects = folders.map((f) => f.project).filter((p): p is GinnungProject => p !== null);
  if (matchingProject(issue, projects)) return "this-project";
  return projects.length > 0 ? "other-project" : "no-project";
}

/** The open folder whose descriptor names the nudge's project, if any. */
export function matchingProject(issue: IssueSubmitted, projects: Array<GinnungProject | null>): GinnungProject | null {
  return projects.find((p): p is GinnungProject => p !== null && isSameProject(p, issue.project)) ?? null;
}

function messageOnlySummary(issue: IssueSubmitted, why: string): string {
  return [
    `# ${issue.title}`,
    "",
    `- Project: \`${issue.project}\``,
    `- Topic: \`${issue.topic}\``,
    `- BCF server: ${issue.bcfBaseUrl}`,
    "",
    `> ${why}`,
    "",
  ].join("\n");
}

export async function handleIssueSubmitted(issue: IssueSubmitted, ui: IssueNudgeUi, deps: IssueNudgeDeps): Promise<NudgeOutcome> {
  const folders = deps.folders();
  for (const f of folders) {
    if (f.error) ui.warn(`Lite-STEP: ginnung.json refused: ${f.error}`);
  }
  const route = routeNudge(issue, folders);
  const outcome: NudgeOutcome = { route, action: undefined, summary: null, promptCopied: false };

  let message: string;
  let action: string;
  if (route === "this-project") {
    message = `1 modelling issue ready: ${issue.title}`;
    action = OPEN_FOR_AGENT;
  } else if (route === "other-project") {
    message = `Issue for another project (${issue.project}): ${issue.title}. Open that project's folder to work on it.`;
    action = SHOW_SUMMARY;
  } else {
    message = `1 modelling issue ready for project ${issue.project}: ${issue.title}. No Ginnung project folder is open here.`;
    action = SHOW_SUMMARY;
  }
  outcome.action = await ui.showInformation(message, action);
  if (outcome.action !== action) return outcome;

  if (route === "this-project") {
    await ui.copy(agentPrompt(issue.project, issue.topic));
    outcome.promptCopied = true;
    void ui.showInformation(`Prompt copied: "${agentPrompt(issue.project, issue.topic)}". Paste it into your agent.`);
  }

  const configured = deps.configuredBcfBaseUrl();
  if (!sameBcfBase(issue.bcfBaseUrl, configured)) {
    // The token goes only to the server the user set; the nudge does not choose it.
    ui.warn(`Lite-STEP: the issue is on ${issue.bcfBaseUrl}, not your BCF server ${configured}; set litestep.bcfBaseUrl to read it.`);
    await ui.openMarkdown(messageOnlySummary(issue, `Not read: this issue is on ${issue.bcfBaseUrl}, and your BCF server is ${configured}.`));
    outcome.summary = "message-only";
    return outcome;
  }
  const client = await deps.client();
  if (!client) {
    await ui.openMarkdown(messageOnlySummary(issue, 'Not read: VS Code is not signed in to Ginnung. Run "Ginnung: Sign In".'));
    outcome.summary = "message-only";
    return outcome;
  }
  try {
    // This project's read goes through its descriptor (its BCF project id); another project's by its own id.
    const own = matchingProject(issue, folders.map((f) => f.project));
    const args = own ? { topic: issue.topic } : { project: issue.project, topic: issue.topic };
    const detail = await getIssue(client, args, { project: own, tempDir: deps.tempDir });
    await ui.openMarkdown(issueMarkdown(detail));
    outcome.summary = "fetched";
  } catch (err) {
    const why = err instanceof Error ? err.message : String(err);
    ui.warn(`Lite-STEP: could not read issue ${issue.topic}: ${why}`);
    await ui.openMarkdown(messageOnlySummary(issue, `Not read: ${why}`));
    outcome.summary = "message-only";
  }
  return outcome;
}
