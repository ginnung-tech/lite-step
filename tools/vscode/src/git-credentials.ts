/**
 * `git credential get` for Ginnung remotes: short-lived (15-minute) single-repository Git tokens
 * minted with this computer's Ginnung sign-in.
 *
 * Where the client token comes from, in order (as `lite-step project`):
 *  1. `GINNUNG_CLIENT_TOKEN` in the environment (CI, an agent given its own token);
 *  2. this computer's sign-in, held by `lite-step auth` in the OS keychain (`ginnung-auth.ts`);
 *  3. `~/.ginnung/client-token.json` (`lite-step auth login --allow-file`, or written by hand).
 *
 * The token goes only to the API it belongs to: a linked remote names its API, and the signed-in token is
 * asked for that API; a token whose API is not the remote's is never sent there. A 401 on the signed-in
 * token signs this computer out (lite-step forgets it), so the next attempt says "sign in".
 *
 * There is no broker and no `git-broker.json` any more: the token was in VS Code's SecretStorage, so a
 * loopback server had to relay it; it is in the OS keychain now, which lite-step reads for any program.
 */

import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { type AuthRunner, NotSignedIn, reportRefused, resolveRunner, signedInToken, type ExecImpl } from "./ginnung-auth";
import {
  CANONICAL_PROJECT_RE,
  DEFAULT_API_BASE_URL,
  GitMintError,
  type GitTokenRequest,
  isLoopbackHostname,
  mintGitToken,
  readGinnungRemoteLink,
  stripTokenQuery,
  validateApiBaseUrl,
} from "./git-remote";

export interface StandaloneTokenFile {
  token: string;
  apiBaseUrl?: string;
}

export interface CredentialQuery {
  protocol?: string;
  host?: string;
  path?: string;
  username?: string;
}

export function getGinnungConfigDir(overrideDir?: string): string {
  const candidate = overrideDir || process.env.GINNUNG_CONFIG_DIR;
  if (candidate?.trim()) {
    return path.resolve(candidate.trim());
  }
  return path.join(os.homedir(), ".ginnung");
}

/** The file the retired credential broker wrote; the extension deletes it when it starts. */
export function getLegacyBrokerFilePath(configDir?: string): string {
  return path.join(getGinnungConfigDir(configDir), "git-broker.json");
}

export function getStandaloneTokenFilePath(configDir?: string): string {
  return path.join(getGinnungConfigDir(configDir), "client-token.json");
}

export const TRUSTED_API_ORIGINS: ReadonlySet<string> = new Set([
  "https://api.ginnung.tech",
]);

export function isTrustedStandaloneApiBaseUrl(
  candidate: string,
  env: NodeJS.ProcessEnv = process.env,
  standaloneApiBaseUrl?: string
): boolean {
  let normalized: string;
  try {
    normalized = validateApiBaseUrl(candidate);
  } catch {
    return false;
  }
  if (TRUSTED_API_ORIGINS.has(normalized)) {
    return true;
  }
  for (const userConfigured of [env.GINNUNG_API_BASE_URL, standaloneApiBaseUrl]) {
    const raw = userConfigured?.trim();
    if (!raw) continue;
    try {
      if (validateApiBaseUrl(raw) === normalized) {
        return true;
      }
    } catch {
      // Ignore malformed env/config entry
    }
  }
  return false;
}

export function parseCredentialInput(stdinText: string): CredentialQuery {
  const query: CredentialQuery = {};
  for (const rawLine of stdinText.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) break;
    const eq = line.indexOf("=");
    if (eq <= 0) continue;
    const key = line.slice(0, eq);
    const value = line.slice(eq + 1);
    if (key === "protocol") query.protocol = value;
    else if (key === "host") query.host = value;
    else if (key === "path") query.path = value;
    else if (key === "username") query.username = value;
  }
  return query;
}

/**
 * Derive a Git token request from an unlinked Cloudflare Artifacts URL path
 * (`/git/<ns>/<userId>.<projectId>.git` or `/git/<ns>/service-(core|pack).git`).
 */
export function parseArtifactsPath(rawPath: string): GitTokenRequest | null {
  const cleaned = trimSlashes(rawPath);
  const parts = cleaned.split("/");
  if (parts.length < 3 || parts[0] !== "git") return null;
  let repoName = parts.at(-1) ?? "";
  if (repoName.endsWith(".git")) {
    repoName = repoName.slice(0, -4);
  }
  if (repoName === "service-core") {
    return { target: "service", repo: "core", scope: "read" };
  }
  if (repoName === "service-pack") {
    return { target: "service", repo: "pack", scope: "read" };
  }
  const dot = repoName.lastIndexOf(".");
  if (dot <= 0) return null;
  const projectId = repoName.slice(dot + 1);
  if (!CANONICAL_PROJECT_RE.test(projectId)) return null;
  return { target: "project", projectId, scope: "write" };
}

function trimSlashes(p: string): string {
  let start = 0;
  let end = p.length;
  while (start < end && p.charCodeAt(start) === 47) start += 1;
  while (end > start && p.charCodeAt(end - 1) === 47) end -= 1;
  return p.slice(start, end);
}

function normalizeUrlPath(p: string): string {
  return trimSlashes(p);
}

function matchesRemoteUrl(query: CredentialQuery, remoteUrlStr: string): boolean {
  let remote: URL;
  try {
    remote = new URL(remoteUrlStr);
  } catch {
    return false;
  }
  const expectedProto = remote.protocol.replace(/:$/, "").toLowerCase();
  const gotProto = (query.protocol || "").toLowerCase();
  if (!gotProto || gotProto !== expectedProto) return false;

  const expectedHost = remote.host.toLowerCase();
  const gotHost = (query.host || "").toLowerCase();
  if (!gotHost || gotHost !== expectedHost) return false;

  if (query.path) {
    if (normalizeUrlPath(query.path) !== normalizeUrlPath(remote.pathname)) {
      return false;
    }
  }
  return true;
}

function isAllowedArtifactsHost(hostWithPort: string): boolean {
  const colonIdx = hostWithPort.lastIndexOf(":");
  const bareHost = (
    colonIdx > 0 && !hostWithPort.endsWith("]") ? hostWithPort.slice(0, colonIdx) : hostWithPort
  ).toLowerCase();
  return bareHost.endsWith(".artifacts.cloudflare.net") || isLoopbackHostname(bareHost);
}

export function readStandaloneClientAuth(
  configDir?: string,
  env: NodeJS.ProcessEnv = process.env
): { token: string; apiBaseUrl?: string } | null {
  const envTok = env.GINNUNG_CLIENT_TOKEN?.trim();
  if (envTok) {
    return {
      token: envTok,
      apiBaseUrl: env.GINNUNG_API_BASE_URL?.trim() || undefined,
    };
  }
  const filePath = getStandaloneTokenFilePath(configDir);
  if (!fs.existsSync(filePath)) return null;
  try {
    const parsed = JSON.parse(fs.readFileSync(filePath, "utf-8")) as Partial<StandaloneTokenFile>;
    if (typeof parsed.token === "string" && parsed.token.trim()) {
      return {
        token: parsed.token.trim(),
        apiBaseUrl: typeof parsed.apiBaseUrl === "string" ? parsed.apiBaseUrl : undefined,
      };
    }
  } catch {
    // Ignore corrupt token file
  }
  return null;
}

async function resolveTargetRequest(
  query: CredentialQuery,
  cwd: string
): Promise<{ req: GitTokenRequest; apiBaseUrl: string; linked: boolean }> {
  const link = await readGinnungRemoteLink(cwd);
  if (link) {
    if (!matchesRemoteUrl(query, link.remoteUrl)) {
      throw new Error(
        `Refusing Ginnung credentials for unmatched remote (${query.protocol || ""}://${query.host || ""}/${query.path || ""})`
      );
    }
    return {
      req: { target: "project", projectId: link.projectId, scope: link.scope },
      apiBaseUrl: link.apiBaseUrl,
      linked: true,
    };
  }

  if (!query.host || !isAllowedArtifactsHost(query.host)) {
    throw new Error(`Refusing Ginnung credentials for non-Artifacts host '${query.host || ""}'`);
  }
  const parsed = query.path ? parseArtifactsPath(query.path) : null;
  if (!parsed) {
    throw new Error(`Cannot resolve Ginnung repository from credential path '${query.path || ""}'`);
  }
  return { req: parsed, apiBaseUrl: DEFAULT_API_BASE_URL, linked: false };
}

/** `GINNUNG_CLIENT_TOKEN` only (the explicit choice that wins over a sign-in). */
function envClientAuth(env: NodeJS.ProcessEnv): { token: string; apiBaseUrl?: string } | null {
  const tok = env.GINNUNG_CLIENT_TOKEN?.trim();
  return tok ? { token: tok, apiBaseUrl: env.GINNUNG_API_BASE_URL?.trim() || undefined } : null;
}

async function mintStandalone(
  auth: { token: string; apiBaseUrl?: string },
  req: GitTokenRequest,
  apiBaseUrl: string,
  linked: boolean,
  env: NodeJS.ProcessEnv,
  fetchImpl: typeof fetch
): Promise<{ username: string; password: string }> {
  const effectiveBase = linked ? apiBaseUrl : auth.apiBaseUrl || apiBaseUrl;
  if (!isTrustedStandaloneApiBaseUrl(effectiveBase, env, auth.apiBaseUrl)) {
    throw new Error(`Refusing to send Ginnung client token to untrusted API base URL '${effectiveBase}'`);
  }
  const minted = await mintGitToken(effectiveBase, auth.token, req, fetchImpl);
  return { username: "x", password: stripTokenQuery(minted.token) };
}

/**
 * Resolve short-lived Basic credentials (`username = x`, `password = <secret>`)
 * for Git `credential get`, checking the repo's remote identity strictly first.
 */
export async function resolveCredentialForRequest(opts: {
  query: CredentialQuery;
  cwd: string;
  configDir?: string;
  env?: NodeJS.ProcessEnv;
  fetchImpl?: typeof fetch;
  /** How to run `lite-step auth`; default: the environment, else ~/.ginnung/lite-step.json. */
  runner?: AuthRunner | null;
  exec?: ExecImpl;
}): Promise<{ username: string; password: string }> {
  const fetchImpl = opts.fetchImpl ?? fetch;
  const env = opts.env ?? process.env;
  const { req, apiBaseUrl, linked } = await resolveTargetRequest(opts.query, opts.cwd);

  const fromEnv = envClientAuth(env);
  if (fromEnv) return mintStandalone(fromEnv, req, apiBaseUrl, linked, env, fetchImpl);

  const runner = opts.runner === undefined ? resolveRunner(env, opts.configDir) : opts.runner;
  let signInProblem: string | null = null;
  if (runner) {
    try {
      // A linked remote names its API; the token is asked for that API and no other.
      const signed = await signedInToken(runner, linked ? apiBaseUrl : undefined, opts.exec);
      const base = validateApiBaseUrl(linked ? apiBaseUrl : signed.api);
      if (validateApiBaseUrl(signed.api) !== base) {
        throw new Error(`Refusing to send this computer's Ginnung token (${signed.api}) to ${base}`);
      }
      try {
        const minted = await mintGitToken(base, signed.token, req, fetchImpl);
        return { username: "x", password: stripTokenQuery(minted.token) };
      } catch (err) {
        if (err instanceof GitMintError && err.status === 401 && (await reportRefused(runner, signed.api, signed.token, opts.exec))) {
          throw new Error(
            "Ginnung refused this computer's sign-in (revoked in Connected apps, or expired), so it is forgotten here: run `lite-step auth login` (or 'Ginnung: Sign In' in VS Code)."
          );
        }
        throw err;
      }
    } catch (err) {
      if (!(err instanceof NotSignedIn)) throw err;
      signInProblem = err.message;
    }
  }

  const fromFile = readStandaloneClientAuth(opts.configDir, {});
  if (fromFile) return mintStandalone(fromFile, req, apiBaseUrl, linked, env, fetchImpl);

  throw new Error(
    signInProblem
      ? `Ginnung Git auth: ${signInProblem} (or 'Ginnung: Sign In' in VS Code, or set GINNUNG_CLIENT_TOKEN).`
      : "Ginnung Git auth: this computer is not signed in. Run `lite-step auth login` or 'Ginnung: Sign In' in VS Code, or set GINNUNG_CLIENT_TOKEN."
  );
}
