/**
 * `ginnung-bcf`: the local agent's BCF tools as a stdio MCP server, bundled
 * to `out/bcf-mcp.js`.
 *
 *   claude mcp add --scope user ginnung-bcf -- node "$HOME/.ginnung/bcf-mcp.js"
 *
 * ("Ginnung: Set Up Agent Issue Tools" in VS Code copies the script there and
 * the line to the clipboard.) VS Code's own agent gets the same server from
 * the extension's MCP server definition, with no setup.
 *
 * Which project: the `ginnung.json` of the folder the agent runs in (or the
 * nearest one up to the clone's root). Its `bcf.projectId` is the tools'
 * default project; another project is refused unless `GINNUNG_BCF_ANY_PROJECT=1`.
 * Its `bcf.baseUrl` must be the BCF server the token is configured for, or
 * every call is refused: a file in a cloned repository never decides where
 * the user's token is sent.
 *
 * Where the token comes from, in order (as `git-credential-ginnung`):
 *  1. the running VS Code extension's loopback broker (`~/.ginnung/git-broker.json`):
 *     the token stays in VS Code's SecretStorage and the broker relays only the
 *     agent's BCF routes, to the BCF server set in VS Code;
 *  2. `GINNUNG_CLIENT_TOKEN`, or `~/.ginnung/client-token.json`, for an agent
 *     run without VS Code. The BCF URL is then `GINNUNG_BCF_BASE_URL`, else
 *     `<GINNUNG_API_BASE_URL or the file's apiBaseUrl or https://api.ginnung.tech>/bcf/2.1`.
 *
 * The token is never written to stdout, stderr or a result.
 */

import {
  BCF_REQUEST_TIMEOUT_MS,
  BcfClient,
  BcfError,
  type BcfMethod,
  type BcfResponse,
  type BcfRequestOptions,
  type BcfTransport,
  checkIfMatch,
  DirectTransport,
  deriveBcfBaseUrl,
  sameBcfBase,
  transportError,
} from "./bcf-client";
import { MCP_SERVER_NAME, TOOL_DEFINITIONS, type ToolContext, callTool } from "./bcf-tools";
import { type GinnungProject, findGinnungProject } from "./ginnung-project";
import { type BrokerFile, readBrokerFile, readStandaloneClientAuth } from "./git-credential-broker";
import { DEFAULT_API_BASE_URL } from "./git-remote";
import { serveMcp, type McpToolResult } from "./mcp-stdio";

export { MCP_SERVER_NAME } from "./bcf-tools";
const VERSION = "1.0.0";

/** Broker refusals, by code, as the agent should read them. */
const BROKER_KINDS: Record<string, BcfError["kind"]> = {
  not_signed_in: "not_signed_in",
  route_not_allowed: "bad_input",
  untrusted_bcf_base_url: "bad_input",
  bad_request: "bad_input",
  timeout: "timeout",
  // The broker reached for the server and failed: the request may have landed, so it is never replayed.
  transport: "server",
};

/**
 * Relays each request through the VS Code extension's broker; the token never
 * leaves VS Code. `expectedBaseUrl` (the project's `bcf.baseUrl`) is checked
 * by the broker against the server set in VS Code.
 */
export class BrokerTransport implements BcfTransport {
  constructor(
    private readonly _broker: BrokerFile,
    private readonly _fetch: typeof fetch = fetch,
    private readonly _expectedBaseUrl: string | null = null,
    private readonly _timeoutMs: number = BCF_REQUEST_TIMEOUT_MS + 5_000
  ) {}

  async request(method: BcfMethod, path: string, body?: unknown, opts?: BcfRequestOptions): Promise<BcfResponse> {
    const ifMatch = checkIfMatch(method, opts);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this._timeoutMs);
    const relay: Record<string, unknown> = { method, path };
    if (body !== undefined) relay.body = body;
    if (ifMatch !== null) relay.ifMatch = ifMatch;
    if (this._expectedBaseUrl) relay.baseUrl = this._expectedBaseUrl;
    let res: Response;
    let data: Record<string, unknown>;
    try {
      res = await this._fetch(`http://127.0.0.1:${this._broker.port}/bcf`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-Broker-Secret": this._broker.secret },
        body: JSON.stringify(relay),
        signal: controller.signal,
      });
      data = (await res.json()) as Record<string, unknown>;
    } catch (err) {
      // Only a refused connection means "the broker is not there", and only then is the
      // request certainly unsent and safe to try on the next tier. Anything else may
      // have reached the server (a comment posted twice), so it is reported, not retried.
      const code = (err as { cause?: { code?: unknown } })?.cause?.code;
      if (code === "ECONNREFUSED") {
        throw new BcfError("transport", "VS Code's Lite-STEP extension is not answering: open VS Code, or set GINNUNG_CLIENT_TOKEN.");
      }
      const e = transportError(err, this._timeoutMs);
      throw e.kind === "transport"
        ? new BcfError("server", "The connection to VS Code's broker broke mid-request; the request may have reached the BCF server. Check before repeating a write.")
        : e;
    } finally {
      clearTimeout(timer);
    }
    if (res.status !== 200) {
      const code = typeof data.code === "string" ? data.code : "transport";
      const message = typeof data.message === "string" ? data.message : `Broker HTTP ${res.status}`;
      throw new BcfError(BROKER_KINDS[code] ?? "transport", message);
    }
    if (typeof data.status !== "number" || typeof data.bodyBase64 !== "string") {
      throw new BcfError("bad_response", "The VS Code broker sent an answer without status or body.");
    }
    return {
      status: data.status,
      contentType: typeof data.contentType === "string" ? data.contentType : "",
      body: Buffer.from(data.bodyBase64, "base64"),
      // An older broker relays no ETag: the PUT then goes without If-Match (BcfClient.setStatus).
      etag: typeof data.etag === "string" ? data.etag : null,
    };
  }
}

/** A tier that refuses every request with one reason (a configuration that must not be used). */
export class RefusingTransport implements BcfTransport {
  constructor(private readonly _error: BcfError) {}
  async request(): Promise<BcfResponse> {
    throw this._error;
  }
}

/** Broker first, then the standalone token; the first that answers wins, per request. */
export class FallbackTransport implements BcfTransport {
  constructor(private readonly _tiers: BcfTransport[]) {}

  async request(method: BcfMethod, path: string, body?: unknown, opts?: BcfRequestOptions): Promise<BcfResponse> {
    let last: unknown = new BcfError(
      "not_signed_in",
      'No Ginnung token: open VS Code with the Lite-STEP extension signed in ("Ginnung: Set Client Token"), or set GINNUNG_CLIENT_TOKEN.'
    );
    for (const tier of this._tiers) {
      try {
        return await tier.request(method, path, body, opts);
      } catch (err) {
        // Only "this tier is not there" falls through; a real answer (or a timeout) is the answer.
        if (err instanceof BcfError && (err.kind === "transport" || err.kind === "not_signed_in")) {
          last = err;
          continue;
        }
        throw err;
      }
    }
    throw last;
  }
}

export function resolveTransport(
  project: GinnungProject | null,
  env: NodeJS.ProcessEnv = process.env,
  fetchImpl: typeof fetch = fetch
): BcfTransport {
  const expected = project?.bcf.baseUrl ?? null;
  const tiers: BcfTransport[] = [];
  const broker = readBrokerFile();
  if (broker) tiers.push(new BrokerTransport(broker, fetchImpl, expected));
  const standalone = readStandaloneClientAuth(undefined, env);
  if (standalone) {
    tiers.push(standaloneTier(standalone.token, standalone.apiBaseUrl, expected, env, fetchImpl));
  }
  return new FallbackTransport(tiers);
}

/** The standalone tier; a bad URL in its configuration refuses that tier only, never the broker. */
function standaloneTier(
  token: string,
  fileApiBaseUrl: string | undefined,
  expected: string | null,
  env: NodeJS.ProcessEnv,
  fetchImpl: typeof fetch
): BcfTransport {
  const api = env.GINNUNG_API_BASE_URL?.trim() || fileApiBaseUrl || DEFAULT_API_BASE_URL;
  let base: string;
  try {
    base = deriveBcfBaseUrl(api, env.GINNUNG_BCF_BASE_URL);
  } catch (err) {
    return new RefusingTransport(
      new BcfError("bad_input", `BCF configuration error (GINNUNG_BCF_BASE_URL / GINNUNG_API_BASE_URL): ${err instanceof Error ? err.message : String(err)}`)
    );
  }
  if (expected && !sameBcfBase(expected, base)) {
    return new RefusingTransport(untrustedBase(expected, base, "GINNUNG_BCF_BASE_URL"));
  }
  return new DirectTransport(base, token, fetchImpl);
}

export function untrustedBase(projectBase: string, configured: string, how: string): BcfError {
  return new BcfError(
    "bad_input",
    `This project's ginnung.json names the BCF server ${projectBase}, but your token is set up for ${configured}. ` +
      `The token is not sent to a server a repository names: set ${how} to ${projectBase} if you trust it.`
  );
}

export function toMcpResult(r: Awaited<ReturnType<typeof callTool>>): McpToolResult {
  if (r.ok) {
    const value = r.value as Record<string, unknown>;
    return { content: [{ type: "text", text: JSON.stringify(value, null, 2) }], structuredContent: value };
  }
  return { content: [{ type: "text", text: `${r.kind}: ${r.error}` }], isError: true };
}

/** The tools' project context for a working directory: the descriptor, or why it was refused. */
export function contextFor(cwd: string, env: NodeJS.ProcessEnv = process.env): ToolContext {
  const allowOtherProjects = env.GINNUNG_BCF_ANY_PROJECT === "1";
  try {
    return { project: findGinnungProject(cwd), allowOtherProjects };
  } catch (err) {
    return { project: null, projectError: err instanceof Error ? err.message : String(err), allowOtherProjects };
  }
}

async function main(): Promise<void> {
  const log = (m: string) => process.stderr.write(`[ginnung-bcf] ${m}\n`);
  const ctx = contextFor(process.env.GINNUNG_PROJECT_DIR?.trim() || process.cwd());
  if (ctx.projectError) log(`ginnung.json refused: ${ctx.projectError}`);
  else if (ctx.project) log(`project ${ctx.project.bcf.projectId} (${ctx.project.dir})`);
  else log("no ginnung.json: every tool needs an explicit project");

  let client: BcfClient;
  try {
    client = new BcfClient(resolveTransport(ctx.project));
  } catch (err) {
    // A malformed GINNUNG_BCF_BASE_URL: still serve, so the agent reads why every call fails.
    const reason = err instanceof Error ? err.message : String(err);
    log(`configuration error: ${reason}`);
    client = new BcfClient(new RefusingTransport(new BcfError("bad_input", `BCF configuration error: ${reason}`)));
  }
  await serveMcp(process.stdin, process.stdout, {
    name: MCP_SERVER_NAME,
    version: VERSION,
    instructions:
      "Modelling issues (BCF topics) submitted for this local agent, in the project of this folder (ginnung.json). " +
      "list_issues finds them; get_issue reads one with its viewpoint snapshot; work in the local clone, commit and push, " +
      "then comment and resolve. Never resolve an issue you did not change.",
    tools: TOOL_DEFINITIONS,
    callTool: async (name, args) => toMcpResult(await callTool(client, name, args, ctx)),
    log,
  });
}

// Run only as the bundled script, never when a test imports this module.
if (require.main === module) {
  main().catch((err) => {
    process.stderr.write(`[ginnung-bcf] fatal: ${err instanceof Error ? err.message : String(err)}\n`);
    process.exit(1);
  });
}
