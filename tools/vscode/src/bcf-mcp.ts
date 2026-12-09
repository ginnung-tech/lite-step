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
 * Where the token comes from, in order (as `git-credential-ginnung` and `lite-step project`):
 *  1. `GINNUNG_CLIENT_TOKEN` (an agent given its own token);
 *  2. this computer's sign-in, from `lite-step auth token` (the OS keychain; `ginnung-auth.ts`). The BCF
 *     URL is that sign-in's API + `/bcf/2.1`, or `GINNUNG_BCF_BASE_URL`;
 *  3. `~/.ginnung/client-token.json`. The BCF URL is then `GINNUNG_BCF_BASE_URL`, else
 *     `<GINNUNG_API_BASE_URL or the file's apiBaseUrl or https://api.ginnung.tech>/bcf/2.1`.
 *
 * The token is never written to stdout, stderr or a result.
 */

import {
  BcfClient,
  BcfError,
  type BcfMethod,
  type BcfResponse,
  type BcfRequestOptions,
  type BcfTransport,
  DirectTransport,
  apiOfBcfBase,
  deriveBcfBaseUrl,
  isAllowedBcfRoute,
  sameBcfBase,
} from "./bcf-client";
import { MCP_SERVER_NAME, TOOL_DEFINITIONS, type ToolContext, callTool } from "./bcf-tools";
import { type GinnungProject, findGinnungProject } from "./ginnung-project";
import { type AuthRunner, type ExecImpl, NotSignedIn, reportRefused, resolveRunner, signedInToken } from "./ginnung-auth";
import { readStandaloneClientAuth } from "./git-credentials";
import { DEFAULT_API_BASE_URL } from "./git-remote";
import { serveMcp, type McpToolResult } from "./mcp-stdio";

export { MCP_SERVER_NAME } from "./bcf-tools";
const VERSION = "1.0.0";

/**
 * This computer's sign-in: the token is asked of `lite-step auth token` on the first request, and again
 * once after a 401 (another program may have renewed it meanwhile; a 401 means the request was not
 * carried out, so repeating it is safe). A second 401 lets lite-step forget the sign-in.
 */
export class SignedInTransport implements BcfTransport {
  private _direct: { transport: DirectTransport; api: string; token: string } | null = null;

  constructor(
    private readonly _runner: AuthRunner,
    private readonly _expectedBaseUrl: string | null,
    private readonly _env: NodeJS.ProcessEnv,
    private readonly _fetch: typeof fetch = fetch,
    private readonly _exec?: ExecImpl
  ) {}

  private async _connect(): Promise<{ transport: DirectTransport; api: string; token: string }> {
    let signed;
    try {
      // The project's BCF server names the API whose sign-in to use (one person may be signed in to two).
      const api = this._expectedBaseUrl ? apiOfBcfBase(this._expectedBaseUrl) ?? undefined : undefined;
      signed = await signedInToken(this._runner, api, this._exec);
    } catch (err) {
      if (err instanceof NotSignedIn) throw new BcfError("not_signed_in", `${err.message} (or 'Ginnung: Sign In' in VS Code).`);
      throw new BcfError("transport", err instanceof Error ? err.message : String(err));
    }
    let base: string;
    try {
      base = deriveBcfBaseUrl(signed.api, this._env.GINNUNG_BCF_BASE_URL);
    } catch (err) {
      throw new BcfError("bad_input", `BCF configuration error (GINNUNG_BCF_BASE_URL): ${err instanceof Error ? err.message : String(err)}`);
    }
    if (this._expectedBaseUrl && !sameBcfBase(this._expectedBaseUrl, base)) {
      throw untrustedBase(this._expectedBaseUrl, base, "this computer's sign-in");
    }
    this._direct = { transport: new DirectTransport(base, signed.token, this._fetch), api: signed.api, token: signed.token };
    return this._direct;
  }

  async request(method: BcfMethod, path: string, body?: unknown, opts?: BcfRequestOptions): Promise<BcfResponse> {
    const first = this._direct ?? (await this._connect());
    const res = await first.transport.request(method, path, body, opts);
    if (res.status !== 401) return res;
    this._direct = null;
    let again;
    try {
      again = await this._connect();
    } catch (err) {
      if (err instanceof BcfError && err.kind === "not_signed_in") return res;
      throw err;
    }
    if (again.token !== first.token) {
      const retried = await again.transport.request(method, path, body, opts);
      if (retried.status !== 401) return retried;
    }
    this._direct = null;
    await reportRefused(this._runner, again.api, again.token, this._exec);
    return res;
  }
}

/** A tier that refuses every request with one reason (a configuration that must not be used). */
export class RefusingTransport implements BcfTransport {
  constructor(private readonly _error: BcfError) {}
  async request(): Promise<BcfResponse> {
    throw this._error;
  }
}

/** The sign-in, then the token file; the first that answers wins, per request. */
export class FallbackTransport implements BcfTransport {
  constructor(private readonly _tiers: BcfTransport[]) {}

  async request(method: BcfMethod, path: string, body?: unknown, opts?: BcfRequestOptions): Promise<BcfResponse> {
    // The agent's tools build their own paths; anything else never leaves this process with the token.
    if (!isAllowedBcfRoute(method, path)) {
      throw new BcfError("bad_input", `${method} ${path.split("?")[0]} is not one of the issue tools' routes.`);
    }
    let last: unknown = new BcfError(
      "not_signed_in",
      "Not signed in to Ginnung: run `lite-step auth login` or 'Ginnung: Sign In' in VS Code, or set GINNUNG_CLIENT_TOKEN."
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
  fetchImpl: typeof fetch = fetch,
  runner: AuthRunner | null = resolveRunner(env),
  exec?: ExecImpl
): BcfTransport {
  const expected = project?.bcf.baseUrl ?? null;
  const envToken = env.GINNUNG_CLIENT_TOKEN?.trim();
  if (envToken) return standaloneTier(envToken, undefined, expected, env, fetchImpl);
  const tiers: BcfTransport[] = [];
  if (runner) tiers.push(new SignedInTransport(runner, expected, env, fetchImpl, exec));
  const file = readStandaloneClientAuth(env.GINNUNG_CONFIG_DIR, {});
  if (file) tiers.push(standaloneTier(file.token, file.apiBaseUrl, expected, env, fetchImpl));
  return new FallbackTransport(tiers);
}

/** The token-file tier; a bad URL in its configuration refuses that tier only, never the sign-in. */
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
