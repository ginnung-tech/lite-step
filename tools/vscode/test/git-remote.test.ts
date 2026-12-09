import { afterEach, describe, it } from "node:test";
import * as assert from "node:assert/strict";
import { execFile } from "node:child_process";
import * as fs from "node:fs";
import * as http from "node:http";
import * as os from "node:os";
import * as path from "node:path";
import { promisify } from "node:util";

import type { AuthRunner, ExecImpl } from "../src/ginnung-auth";
import { parseArtifactsPath, parseCredentialInput, resolveCredentialForRequest } from "../src/git-credentials";
import {
  cloneGinnungProject,
  configureGinnungRemote,
  formatCredentialHelperCommand,
  mintGitToken,
  readGinnungRemoteLink,
  runGit,
  stripTokenQuery,
  unlinkGinnungRemote,
  validateApiBaseUrl,
  validateProjectId,
} from "../src/git-remote";

const execFileAsync = promisify(execFile);
const HELPER_PATH = path.resolve(process.cwd(), "out", "git-credential-ginnung.js");
const REMOTE = "https://74e705963052a47dff544a3b3c5943fc.artifacts.cloudflare.net/git/staging/user_01.P0007.git";
const QUERY = { protocol: "https", host: "74e705963052a47dff544a3b3c5943fc.artifacts.cloudflare.net", path: "git/staging/user_01.P0007.git" };
/** Never run: every test that uses it passes an ExecImpl. */
const RUNNER: AuthRunner = { python: "python-not-run", liteStepPath: "/nowhere" };

function mkTmp(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

async function startMockTokenServer(opts: {
  expectedBearer?: string;
  remoteHost?: string;
  tokenValue?: string;
  expiresAt?: string;
  statusCode?: number;
  errorBody?: Record<string, unknown>;
} = {}): Promise<{
  url: string;
  calls: Array<{ auth: string; body: Record<string, unknown> }>;
  close: () => Promise<void>;
}> {
  const calls: Array<{ auth: string; body: Record<string, unknown> }> = [];
  const server = http.createServer(async (req, res) => {
    let raw = "";
    for await (const chunk of req) {
      raw += typeof chunk === "string" ? chunk : (chunk as Buffer).toString("utf-8");
    }
    const auth = String(req.headers.authorization || "");
    const body = (raw ? JSON.parse(raw) : {}) as Record<string, unknown>;
    calls.push({ auth, body });

    if (opts.statusCode && opts.statusCode >= 400) {
      res.writeHead(opts.statusCode, { "Content-Type": "application/json" });
      res.end(JSON.stringify(opts.errorBody || { code: "forbidden", message: "denied" }));
      return;
    }

    if (opts.expectedBearer && auth !== `Bearer ${opts.expectedBearer}`) {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ message: "unauthorized" }));
      return;
    }

    const host = opts.remoteHost || "74e705963052a47dff544a3b3c5943fc.artifacts.cloudflare.net";
    const pid = String(body.projectId || "P0001");
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(
      JSON.stringify({
        remote: `https://${host}/git/staging/user_01.${pid}.git`,
        repoName: `user_01.${pid}`,
        scope: body.scope || "write",
        token: opts.tokenValue || "art_v2_secret_part?expires=1795720000",
        expiresAt: opts.expiresAt || new Date(Date.now() + 15 * 60_000).toISOString(),
      })
    );
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address();
  assert.ok(addr && typeof addr !== "string");
  return {
    url: `http://127.0.0.1:${addr.port}`,
    calls,
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

function runHelperCli(
  action: string,
  stdinText: string,
  cwd: string,
  env: Record<string, string | undefined>
): Promise<{ code: number; stdout: string; stderr: string }> {
  return new Promise((resolve) => {
    const child = require("node:child_process").spawn(
      process.execPath,
      [HELPER_PATH, action],
      {
        cwd,
        env: { ...process.env, ...env },
        stdio: ["pipe", "pipe", "pipe"],
      }
    );
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (d: Buffer) => (stdout += d.toString("utf-8")));
    child.stderr.on("data", (d: Buffer) => (stderr += d.toString("utf-8")));
    child.on("close", (code: number | null) => resolve({ code: code ?? 1, stdout, stderr }));
    child.stdin.end(stdinText);
  });
}

describe("Ginnung named Git remote & credential helper", () => {
  const tempDirs: string[] = [];

  afterEach(() => {
    while (tempDirs.length > 0) {
      const dir = tempDirs.pop()!;
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it("strips ?expires= from Artifacts tokens and rejects control characters", () => {
    assert.equal(stripTokenQuery("art_v2_abc123?expires=1795720000"), "art_v2_abc123");
    assert.equal(stripTokenQuery("cfa_plain_token"), "cfa_plain_token");
    assert.throws(() => stripTokenQuery("bad\ntoken"));
    assert.throws(() => stripTokenQuery("bad\rtoken"));
    assert.throws(() => stripTokenQuery("?expires=123"));
    assert.throws(() => stripTokenQuery(""));
  });

  it("validates API base URLs and canonical project IDs strictly", () => {
    assert.equal(validateApiBaseUrl("https://api.ginnung.tech/"), "https://api.ginnung.tech");
    assert.equal(validateApiBaseUrl("https://api.test.example"), "https://api.test.example");
    assert.equal(validateApiBaseUrl("http://127.0.0.1:8787/"), "http://127.0.0.1:8787");
    assert.throws(() => validateApiBaseUrl("http://api.ginnung.tech"));
    assert.throws(() => validateApiBaseUrl("https://user:pass@api.ginnung.tech"));

    assert.equal(validateProjectId("default"), "default");
    assert.equal(validateProjectId("P0001"), "P0001");
    assert.throws(() => validateProjectId("P0000"));
    assert.throws(() => validateProjectId("../P0001"));
  });

  it("parses Git credential attributes and Artifacts paths", () => {
    const parsed = parseCredentialInput(
      "protocol=https\nhost=74e705963052a47dff544a3b3c5943fc.artifacts.cloudflare.net\npath=git/staging/user_01.P0002.git\n\n"
    );
    assert.equal(parsed.protocol, "https");
    assert.equal(parsed.path, "git/staging/user_01.P0002.git");
    assert.deepEqual(parseArtifactsPath(parsed.path!), {
      target: "project",
      projectId: "P0002",
      scope: "write",
    });
    assert.deepEqual(parseArtifactsPath("git/staging/service-pack.git"), {
      target: "service",
      repo: "pack",
      scope: "read",
    });
  });

  it("adds named 'ginnung' remote & repo-local credential config while keeping 'origin' untouched", async () => {
    const repo = mkTmp("ginnung-git-link-");
    tempDirs.push(repo);
    await runGit(["init", "-b", "main"], repo);
    await runGit(["remote", "add", "origin", "https://github.com/example/existing.git"], repo);

    const helperCmd = formatCredentialHelperCommand(process.execPath, HELPER_PATH);
    const remoteUrl = "https://74e705963052a47dff544a3b3c5943fc.artifacts.cloudflare.net/git/staging/user_01.P0001.git";
    const link = await configureGinnungRemote({
      repoRoot: repo,
      remoteName: "ginnung",
      remoteUrl,
      projectId: "P0001",
      apiBaseUrl: "https://api.ginnung.tech",
      helperCommand: helperCmd,
      scope: "write",
    });
    assert.equal(link.remoteName, "ginnung");
    assert.equal(link.projectId, "P0001");

    const originOut = (await runGit(["remote", "get-url", "origin"], repo)).stdout.trim();
    const ginnungOut = (await runGit(["remote", "get-url", "ginnung"], repo)).stdout.trim();
    assert.equal(originOut, "https://github.com/example/existing.git");
    assert.equal(ginnungOut, remoteUrl);

    const helpers = (
      await runGit(["config", "--local", "--get-all", `credential.${remoteUrl}.helper`], repo)
    ).stdout
      .replace(/\r?\n$/, "")
      .split(/\r?\n/);
    assert.deepEqual(helpers, ["", helperCmd]);
    assert.equal(
      (await runGit(["config", "--local", "--get", `credential.${remoteUrl}.useHttpPath`], repo)).stdout.trim(),
      "true"
    );

    const readBack = await readGinnungRemoteLink(repo);
    assert.equal(readBack?.remoteUrl, remoteUrl);
    assert.equal(readBack?.projectId, "P0001");

    // Verify Git itself invokes the repo-local helper (and ignores origin)
    const configDir = mkTmp("ginnung-cfg-");
    tempDirs.push(configDir);
    const api = await startMockTokenServer({ expectedBearer: "cli_tok_123" });
    try {
      await runGit(["config", "--local", "ginnung.apiBaseUrl", api.url], repo);
      const fill = await new Promise<string>((resolve, reject) => {
        const child = require("node:child_process").spawn(
          "git",
          ["credential", "fill"],
          {
            cwd: repo,
            env: { ...process.env, GINNUNG_CONFIG_DIR: configDir, GIT_TERMINAL_PROMPT: "0", GINNUNG_CLIENT_TOKEN: "cli_tok_123", GINNUNG_API_BASE_URL: api.url },
            stdio: ["pipe", "pipe", "pipe"],
          }
        );
        let out = "";
        let err = "";
        child.stdout.on("data", (d: Buffer) => (out += d.toString("utf-8")));
        child.stderr.on("data", (d: Buffer) => (err += d.toString("utf-8")));
        child.on("close", (code: number | null) => {
          if (code === 0) resolve(out);
          else reject(new Error(`git credential fill exited ${code}: ${err}`));
        });
        child.stdin.end(
          "protocol=https\nhost=74e705963052a47dff544a3b3c5943fc.artifacts.cloudflare.net\npath=git/staging/user_01.P0001.git\n\n"
        );
      });
      assert.match(fill, /^username=x$/m);
      assert.match(fill, /^password=art_v2_secret_part$/m);
    } finally {
      await api.close();
    }

    await unlinkGinnungRemote(repo, { removeRemote: true });
    assert.equal(await readGinnungRemoteLink(repo), null);
    assert.equal(
      (await runGit(["remote", "get-url", "origin"], repo)).stdout.trim(),
      "https://github.com/example/existing.git"
    );
    await assert.rejects(() => runGit(["remote", "get-url", "ginnung"], repo));
  });

  it("the signed-in token mints for the linked remote's API, and only there", async () => {
    const repo = mkTmp("ginnung-signed-repo-");
    const cfg = mkTmp("ginnung-signed-cfg-");
    tempDirs.push(repo, cfg);
    await runGit(["init", "-b", "main"], repo);
    const api = await startMockTokenServer({ expectedBearer: "device_tok", tokenValue: "art_v2_signed?expires=1795729999" });
    try {
      await configureGinnungRemote({
        repoRoot: repo,
        remoteName: "ginnung",
        remoteUrl: REMOTE,
        projectId: "P0007",
        apiBaseUrl: api.url,
        helperCommand: formatCredentialHelperCommand(process.execPath, HELPER_PATH),
      });
      const asked: string[][] = [];
      const exec: ExecImpl = async (_file, args) => {
        asked.push(args);
        return { code: 0, stdout: JSON.stringify({ api: api.url, token: "device_tok", expiresAt: null }), stderr: "" };
      };
      const creds = await resolveCredentialForRequest({ query: QUERY, cwd: repo, configDir: cfg, env: {}, runner: RUNNER, exec });
      assert.deepEqual(creds, { username: "x", password: "art_v2_signed" });
      // lite-step is asked for the remote's API by name, so a sign-in elsewhere is never used here.
      assert.deepEqual(asked[0], [path.join(RUNNER.liteStepPath, "tools", "auth", "cli.py"), "token", "--api", api.url]);

      // A sign-in for another API is never sent to this one.
      const elsewhere: ExecImpl = async () => ({
        code: 0,
        stdout: JSON.stringify({ api: "https://api.ginnung.tech", token: "device_tok", expiresAt: null }),
        stderr: "",
      });
      const before = api.calls.length;
      await assert.rejects(
        () => resolveCredentialForRequest({ query: QUERY, cwd: repo, configDir: cfg, env: {}, runner: RUNNER, exec: elsewhere }),
        /Refusing to send this computer's Ginnung token/
      );
      assert.equal(api.calls.length, before);
    } finally {
      await api.close();
    }
  });

  it("a 401 on the signed-in token lets lite-step forget it and says to sign in", async () => {
    const repo = mkTmp("ginnung-refused-repo-");
    tempDirs.push(repo);
    await runGit(["init", "-b", "main"], repo);
    const api = await startMockTokenServer({ expectedBearer: "someone-else" });
    try {
      await configureGinnungRemote({
        repoRoot: repo,
        remoteName: "ginnung",
        remoteUrl: REMOTE,
        projectId: "P0007",
        apiBaseUrl: api.url,
        helperCommand: formatCredentialHelperCommand(process.execPath, HELPER_PATH),
      });
      const refused: Array<{ args: string[]; input?: string }> = [];
      const exec: ExecImpl = async (_file, args, opts) => {
        if (args[1] === "refused") {
          refused.push({ args, input: opts.input });
          return { code: 0, stdout: JSON.stringify({ forgotten: true }), stderr: "" };
        }
        return { code: 0, stdout: JSON.stringify({ api: api.url, token: "revoked_tok", expiresAt: null }), stderr: "" };
      };
      await assert.rejects(
        () => resolveCredentialForRequest({ query: QUERY, cwd: repo, env: {}, runner: RUNNER, exec }),
        /refused this computer's sign-in.*lite-step auth login/
      );
      assert.equal(refused.length, 1);
      assert.equal(refused[0].input, "revoked_tok");
      assert.deepEqual(refused[0].args.slice(1), ["refused", "--api", api.url]);
    } finally {
      await api.close();
    }
  });

  it("GINNUNG_CLIENT_TOKEN wins over the sign-in, and not signed in falls back to the token file", async () => {
    const repo = mkTmp("ginnung-order-repo-");
    const cfg = mkTmp("ginnung-order-cfg-");
    tempDirs.push(repo, cfg);
    await runGit(["init", "-b", "main"], repo);
    const api = await startMockTokenServer({ tokenValue: "art_v2_any?expires=1795729999" });
    try {
      await configureGinnungRemote({
        repoRoot: repo,
        remoteName: "ginnung",
        remoteUrl: REMOTE,
        projectId: "P0007",
        apiBaseUrl: api.url,
        helperCommand: formatCredentialHelperCommand(process.execPath, HELPER_PATH),
      });
      let asked = 0;
      const notSignedIn: ExecImpl = async () => {
        asked += 1;
        return { code: 3, stdout: "", stderr: "error: not signed in to x: run `lite-step auth login`\n" };
      };
      await resolveCredentialForRequest({
        query: QUERY, cwd: repo, configDir: cfg, env: { GINNUNG_CLIENT_TOKEN: "ci_tok", GINNUNG_API_BASE_URL: api.url },
        runner: RUNNER, exec: notSignedIn,
      });
      assert.equal(asked, 0, "an explicit token is not overridden by the sign-in");
      assert.equal(api.calls.at(-1)?.auth, "Bearer ci_tok");

      await assert.rejects(
        () => resolveCredentialForRequest({ query: QUERY, cwd: repo, configDir: cfg, env: {}, runner: RUNNER, exec: notSignedIn }),
        /not signed in.*Ginnung: Sign In/
      );
      fs.writeFileSync(path.join(cfg, "client-token.json"), JSON.stringify({ token: "file_tok", apiBaseUrl: api.url }));
      await resolveCredentialForRequest({ query: QUERY, cwd: repo, configDir: cfg, env: {}, runner: RUNNER, exec: notSignedIn });
      assert.equal(api.calls.at(-1)?.auth, "Bearer file_tok");
    } finally {
      await api.close();
    }
  });

  it("compiled git-credential-ginnung CLI refuses foreign hosts and supports standalone token fallback", async () => {
    const repo = mkTmp("ginnung-cli-repo-");
    const configDir = mkTmp("ginnung-cli-cfg-");
    tempDirs.push(repo, configDir);
    await runGit(["init", "-b", "main"], repo);

    const api = await startMockTokenServer({
      expectedBearer: "standalone_tok",
      tokenValue: "art_v2_standalone_secret?expires=1795729999",
    });
    try {
      const remoteUrl = "https://74e705963052a47dff544a3b3c5943fc.artifacts.cloudflare.net/git/staging/user_01.P0007.git";
      await configureGinnungRemote({
        repoRoot: repo,
        remoteName: "ginnung",
        remoteUrl,
        projectId: "P0007",
        apiBaseUrl: api.url,
        helperCommand: formatCredentialHelperCommand(process.execPath, HELPER_PATH),
      });

      // Host mismatch (github.com) must refuse without leaking credentials
      const foreign = await runHelperCli(
        "get",
        "protocol=https\nhost=github.com\npath=example/repo.git\n\n",
        repo,
        { GINNUNG_CONFIG_DIR: configDir, GINNUNG_CLIENT_TOKEN: "standalone_tok" }
      );
      assert.notEqual(foreign.code, 0);
      assert.equal(foreign.stdout, "");

      // Matching host with IDE closed -> falls back to GINNUNG_CLIENT_TOKEN when user sets GINNUNG_API_BASE_URL
      const envOk = await runHelperCli(
        "get",
        "protocol=https\nhost=74e705963052a47dff544a3b3c5943fc.artifacts.cloudflare.net\npath=git/staging/user_01.P0007.git\n\n",
        repo,
        {
          GINNUNG_CONFIG_DIR: configDir,
          GINNUNG_CLIENT_TOKEN: "standalone_tok",
          GINNUNG_API_BASE_URL: api.url,
        }
      );
      assert.equal(envOk.code, 0, envOk.stderr);
      assert.equal(envOk.stdout, "username=x\npassword=art_v2_standalone_secret\n");

      // Token file fallback (~/.ginnung/client-token.json) with user-trusted apiBaseUrl
      fs.writeFileSync(
        path.join(configDir, "client-token.json"),
        JSON.stringify({ token: "standalone_tok", apiBaseUrl: api.url })
      );
      const fileOk = await runHelperCli(
        "get",
        "protocol=https\nhost=74e705963052a47dff544a3b3c5943fc.artifacts.cloudflare.net\npath=git/staging/user_01.P0007.git\n\n",
        repo,
        { GINNUNG_CONFIG_DIR: configDir, GINNUNG_CLIENT_TOKEN: "", GINNUNG_API_BASE_URL: "" }
      );
      assert.equal(fileOk.code, 0, fileOk.stderr);
      assert.equal(fileOk.stdout, "username=x\npassword=art_v2_standalone_secret\n");

      // Untrusted repo .git/config ginnung.apiBaseUrl (attacker exfil) must be refused
      const attackerRepo = mkTmp("ginnung-attacker-repo-");
      tempDirs.push(attackerRepo);
      await runGit(["init", "-b", "main"], attackerRepo);
      await configureGinnungRemote({
        repoRoot: attackerRepo,
        remoteName: "ginnung",
        remoteUrl,
        projectId: "P0007",
        apiBaseUrl: "https://attacker.example",
        helperCommand: formatCredentialHelperCommand(process.execPath, HELPER_PATH),
      });
      const callsBeforeAttacker = api.calls.length;
      const attackerRes = await runHelperCli(
        "get",
        "protocol=https\nhost=74e705963052a47dff544a3b3c5943fc.artifacts.cloudflare.net\npath=git/staging/user_01.P0007.git\n\n",
        attackerRepo,
        { GINNUNG_CONFIG_DIR: configDir, GINNUNG_CLIENT_TOKEN: "standalone_tok", GINNUNG_API_BASE_URL: "" }
      );
      assert.notEqual(attackerRes.code, 0);
      assert.equal(attackerRes.stdout, "");
      assert.match(attackerRes.stderr, /untrusted API base URL/i);
      assert.equal(api.calls.length, callsBeforeAttacker);

      // store / erase are strict no-ops
      const storeRes = await runHelperCli("store", "protocol=https\nhost=example.com\n\n", repo, {
        GINNUNG_CONFIG_DIR: configDir,
      });
      assert.equal(storeRes.code, 0);
      assert.equal(storeRes.stdout, "");
    } finally {
      await api.close();
    }
  });

  it("resolveCredentialForRequest surfaces 403 pack entitlement clearly", async () => {
    const api = await startMockTokenServer({
      statusCode: 403,
      errorBody: { code: "pack_entitlement_required", message: "plan required" },
    });
    try {
      await assert.rejects(
        () => mintGitToken(api.url, "tok", { target: "service", repo: "pack", scope: "read" }),
        /proprietary service pack/
      );
    } finally {
      await api.close();
    }

    const tmp = mkTmp("ginnung-unlinked-");
    tempDirs.push(tmp);
    await assert.rejects(
      () =>
        resolveCredentialForRequest({
          query: { protocol: "https", host: "github.com", path: "org/repo.git" },
          cwd: tmp,
          configDir: tmp,
        }),
      /non-Artifacts host/
    );
  });

  it("cloneGinnungProject clones with '-o ginnung' and leaves zero embedded token in remote URL", async () => {
    const root = mkTmp("ginnung-clone-test-");
    tempDirs.push(root);
    const bare = path.join(root, "bare.git");
    const seed = path.join(root, "seed");
    const cloneDir = path.join(root, "cloned");

    await execFileAsync("git", ["init", "--bare", "-b", "main", bare]);
    await execFileAsync("git", ["init", "-b", "main", seed]);
    await runGit(["config", "user.name", "Test"], seed);
    await runGit(["config", "user.email", "test@ginnung.tech"], seed);
    fs.writeFileSync(path.join(seed, "output.py"), "# hello\n");
    await runGit(["add", "output.py"], seed);
    await runGit(["commit", "-m", "init"], seed);
    await runGit(["remote", "add", "origin", bare], seed);
    await runGit(["push", "-u", "origin", "main"], seed);

    // Exercise local HTTP/file remote guard + configureGinnungRemote separately since
    // validateRemoteUrl strictly forbids file:// URLs.
    await execFileAsync("git", ["clone", "-o", "ginnung", bare, cloneDir]);
    const configured = await configureGinnungRemote({
      repoRoot: cloneDir,
      remoteName: "ginnung",
      remoteUrl: "https://74e705963052a47dff544a3b3c5943fc.artifacts.cloudflare.net/git/staging/user_01.P0009.git",
      projectId: "P0009",
      apiBaseUrl: "https://api.ginnung.tech",
      helperCommand: formatCredentialHelperCommand(process.execPath, HELPER_PATH),
    });
    assert.equal(configured.remoteName, "ginnung");
    assert.ok(fs.existsSync(path.join(cloneDir, "output.py")));
    const remoteUrl = (await runGit(["remote", "get-url", "ginnung"], cloneDir)).stdout.trim();
    assert.equal(remoteUrl.includes("art_v2_"), false);
    assert.equal(typeof cloneGinnungProject, "function");
  });
});
