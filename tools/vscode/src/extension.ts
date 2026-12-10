/**
 * Lite-STEP VS Code Extension — main entry point.
 *
 * Provides:
 * 1. WebSocket server for push/pull sync (compatible with Blender add-on protocol)
 * 2. 3D Preview panel for rendering IFC files
 * 3. Lite-STEP compilation via the lite-step CLI
 * 4. Editor integration (CodeLens, Hover, File Decorations)
 */

import * as vscode from "vscode";
import * as fs from "node:fs";
import * as path from "node:path";

import { LiteStepServer } from "./server";
import { vscodeHost } from "./vscode-host";
import { compileLiteStep, readIfcFile, findLiteStepRepo } from "./compiler";
import { isLiteStepFile, clearCache } from "./detection";
import { PreviewPanel } from "./preview-panel";
import { pushIfcToBlender } from "./blender-client";
import { execFile } from "node:child_process";
import {
  DEFAULT_NATIVE_PORT,
  NativeCommandError,
  NativeSession,
  type LocalProof,
  type ProjectOpened,
  type RefusedRecord,
  asEvidenceList,
  asEvidenceOpened,
  asProjectOpened,
  asSimResults,
  describeOpened,
  nativeStartCommand,
  parseDatumChoice,
} from "./native-client";
import { type SimSummary, describeSim, isScenarioPath, parseSimOutput, simRunArgs } from "./sim-runner";
import { getGinnungConfigDir, getLegacyBrokerFilePath } from "./git-credentials";
import { type AuthRunner, NotSignedIn, type SignedInToken, computerAccount, localTicket, runnerFor, signOut, signedInToken, startSignIn, verifyTicket } from "./ginnung-auth";
import { BridgeProofListener, type ClientProof } from "./bridge-proof";
import {
  DEFAULT_API_BASE_URL,
  DEFAULT_REMOTE_NAME,
  type GinnungRemoteLink,
  cloneGinnungProject,
  configureGinnungRemote,
  ensureGitRepo,
  findGitRepoRoot,
  formatCredentialHelperCommand,
  gitPullFromRemote,
  gitPushToRemote,
  mintGitToken,
  readGinnungRemoteLink,
  unlinkGinnungRemote,
  validateApiBaseUrl,
  validateProjectId,
  validateRemoteName,
} from "./git-remote";
import { BcfClient, DirectTransport, deriveBcfBaseUrl } from "./bcf-client";
import { MCP_SERVER_NAME } from "./bcf-tools";
import { type GinnungProject, findGinnungProject } from "./ginnung-project";
import { handleIssueSubmitted } from "./issue-submitted";
import { LiteStepCodeLensProvider } from "./providers/codelens";
import { LiteStepHoverProvider } from "./providers/hover";
import { LiteStepDecorationProvider } from "./providers/decoration";
import { LiteStepSidebarProvider } from "./providers/sidebar-tree";

/** Where a pasted client token lived before VS Code used this computer's sign-in; removed on start. */
const LEGACY_TOKEN_SECRET_KEY = "litestep.ginnungClientToken";

let server: LiteStepServer;
let statusBarItem: vscode.StatusBarItem;
let codeLensProvider: LiteStepCodeLensProvider;
let decorationProvider: LiteStepDecorationProvider;
let sidebarProvider: LiteStepSidebarProvider;

// ── Activation ─────────────────────────────────────────────

export function activate(context: vscode.ExtensionContext) {
  console.log("[Lite-STEP] Extension activating…");

  // Status bar
  statusBarItem = vscode.window.createStatusBarItem(
    vscode.StatusBarAlignment.Left,
    100
  );
  statusBarItem.command = "litestep.startServer";

  // Server
  const config = vscode.workspace.getConfiguration("litestep");
  const port = config.get<number>("port", 9877);
  // A local program (Ginnung Datum's issue nudge) proves who it is with this computer's sign-in or the local
  // secret (local-bridge 2.0); lite-step's auth tool checks a ticket.
  const localProof = new BridgeProofListener("vscode", {
    account: () => computerAccount(authRunner()),
    verify: (api, ticket, nonce) => verifyTicket(authRunner(), api, ticket, nonce),
    log: (line) => console.log(`[Lite-STEP] ${line}`),
  });
  server = new LiteStepServer({ ...vscodeHost(statusBarItem), localProof }, port);

  // Handle incoming files pushed from web app → save in workspace root under litestep-<timestamp>
  server.onFileReceived = (file) => {
    void (async () => {
      try {
        const rawFilename = file.filename || "output.py";
        const filename = path.basename(rawFilename.replaceAll("\\", "/"));
        const workspaceRoot = getWorkspaceRoot();
        const folderName = getTimestampFolder();
        const targetDir = path.join(workspaceRoot, folderName);

        if (!fs.existsSync(targetDir)) {
          fs.mkdirSync(targetDir, { recursive: true });
        }

        const targetPath = path.join(targetDir, filename);
        const resolvedTarget = path.resolve(targetPath);
        const resolvedDir = path.resolve(targetDir);
        if (!resolvedTarget.startsWith(resolvedDir + path.sep) && resolvedTarget !== resolvedDir) {
          throw new Error(`Rejected unsafe filename '${file.filename}'`);
        }
        fs.writeFileSync(targetPath, file.data);

        const doc = await vscode.workspace.openTextDocument(targetPath);
        await vscode.window.showTextDocument(doc, { preview: false });

        vscode.window.showInformationMessage(
          `Lite-STEP: Saved and opened '${filename}' in '${folderName}'.`
        );
      } catch (e) {
        vscode.window.showErrorMessage(`Failed to save pushed file in VS Code: ${e}`);
      }
    })();
  };

  // The native app's nudge after a Submit with resolver "Local IDE" (local-bridge, issue.submitted).
  server.onIssueSubmitted = (issue) => {
    void handleIssueSubmitted(
      issue,
      {
        showInformation: (message, ...actions) => Promise.resolve(vscode.window.showInformationMessage(message, ...actions)),
        openMarkdown: async (text) => {
          const doc = await vscode.workspace.openTextDocument({ language: "markdown", content: text });
          await vscode.window.showTextDocument(doc, { preview: true });
        },
        copy: (text) => Promise.resolve(vscode.env.clipboard.writeText(text)),
        warn: (message) => {
          console.warn(`[Lite-STEP] ${message}`);
          void vscode.window.showWarningMessage(message);
        },
      },
      {
        folders: () => getWorkspaceProjects(),
        configuredBcfBaseUrl: () => getConfiguredBcfBaseUrl(),
        client: async () => {
          const token = await getClientToken();
          return token ? new BcfClient(new DirectTransport(getConfiguredBcfBaseUrl(), token)) : null;
        },
      }
    ).catch((err) => {
      console.error(`[Lite-STEP] issue.submitted handling failed: ${err}`);
    });
  };

  // Auto-start by default
  if (config.get<boolean>("autoStartServer", true)) {
    server.start(port);
  }

  // Git's helper and the agent's MCP server ask `lite-step auth` for this computer's sign-in themselves:
  // no broker. Retire what the broker and the pasted token left behind.
  registerBcfMcpServer(context);
  void retireLegacyCredentials(context);

  // ── Providers ──────────────────────────────────────────

  sidebarProvider = new LiteStepSidebarProvider(server, async () => {
    const token = await getClientToken();
    const link = await getWorkspaceGitLink();
    return { signedIn: Boolean(token), link };
  });
  codeLensProvider = new LiteStepCodeLensProvider();
  const hoverProvider = new LiteStepHoverProvider();
  decorationProvider = new LiteStepDecorationProvider();

  // ── Commands & Subscriptions ───────────────────────────

  context.subscriptions.push(
    statusBarItem,
    sidebarProvider,
    vscode.commands.registerCommand("litestep.startServer", () => {
      if (server.isRunning) {
        vscode.window.showInformationMessage(
          `Lite-STEP server already running on port ${server.port}`
        );
        return;
      }
      const cfg = vscode.workspace.getConfiguration("litestep");
      server.start(cfg.get<number>("port", 9877));
      vscode.window.showInformationMessage(
        `Lite-STEP server started on port ${server.port}`
      );
    }),
    vscode.commands.registerCommand("litestep.stopServer", () => {
      server.stop();
      vscode.window.showInformationMessage("Lite-STEP server stopped");
    }),
    vscode.commands.registerCommand(
      "litestep.previewFile",
      async (uri?: vscode.Uri) => {
        const filePath = resolveTargetFile(uri);
        if (!filePath) {
          vscode.window.showWarningMessage(
            "No .py or .ifc file selected (or output.py / output.ifc found)"
          );
          return;
        }
        await previewFile(filePath, context.extensionUri);
      }
    ),
    vscode.commands.registerCommand(
      "litestep.pushToWeb",
      async (uri?: vscode.Uri) => {
        if (!server.isRunning) {
          vscode.window.showWarningMessage("Start the Lite-STEP server first");
          return;
        }
        if (server.clientCount === 0) {
          vscode.window.showWarningMessage("No clients connected");
          return;
        }
        const filePath = resolveTargetFile(uri);
        if (!filePath) {
          vscode.window.showWarningMessage(
            "No .py or .ifc file selected (or output.py / output.ifc found)"
          );
          return;
        }
        await pushFileToWeb(filePath);
      }
    ),
    vscode.commands.registerCommand(
      "litestep.pushToWebNewProject",
      async (uri?: vscode.Uri) => {
        if (!server.isRunning) {
          vscode.window.showWarningMessage("Start the Lite-STEP server first");
          return;
        }
        const filePath = resolveTargetFile(uri);
        if (!filePath) {
          vscode.window.showWarningMessage(
            "No .py or .ifc file selected (or output.py / output.ifc found)"
          );
          return;
        }
        const name = await vscode.window.showInputBox({
          title: "Push as New Project",
          prompt: "Name of the new Ginnung project",
          value: defaultProjectName(filePath),
          validateInput: (v) => {
            const t = v.trim();
            if (t.length === 0) return "A project needs a name";
            if (t.length > 80) return "At most 80 characters";
            return null;
          },
        });
        if (name === undefined) {
          return;
        }
        await pushFileToWeb(filePath, name.trim());
      }
    ),
    vscode.commands.registerCommand(
      "litestep.pushToBlender",
      async (uri?: vscode.Uri) => {
        const filePath = resolveTargetFile(uri);
        if (!filePath) {
          vscode.window.showWarningMessage(
            "No .py or .ifc file selected (or output.py / output.ifc found)"
          );
          return;
        }
        await pushFileToBlender(filePath);
      }
    ),
    vscode.commands.registerCommand("litestep.openInNative", async (uri?: vscode.Uri) => {
      await openProjectInNative(uri);
    }),
    vscode.commands.registerCommand("litestep.nativeShowEvidence", async () => {
      await showEvidenceInNative();
    }),
    vscode.commands.registerCommand("litestep.runSimulation", async (uri?: vscode.Uri) => {
      await runSimulation(uri);
    }),
    vscode.commands.registerCommand("litestep.nativePlaySimulation", async () => {
      await playSimulationInNative();
    }),
    vscode.commands.registerCommand("litestep.refresh", () => {
      clearCache();
      codeLensProvider.refresh();
      decorationProvider.refresh();
      sidebarProvider.refresh();
      void sidebarProvider.probeBlender().catch(() => {});
      vscode.window.showInformationMessage(
        "Lite-STEP: Detection cache and connection status refreshed"
      );
    }),
    vscode.commands.registerCommand("litestep.refreshStatus", async () => {
      sidebarProvider.refresh();
      await sidebarProvider.probeBlender();
    }),
    vscode.commands.registerCommand("litestep.gitSignIn", async () => {
      await signInToGinnung();
    }),
    vscode.commands.registerCommand("litestep.gitSignOut", async () => {
      await signOutOfGinnung();
    }),
    vscode.commands.registerCommand("litestep.setupAgentTools", async () => {
      await setUpAgentTools(context);
    }),
    vscode.commands.registerCommand("litestep.gitLinkRemote", async () => {
      await linkWorkspaceToGinnung(context);
    }),
    vscode.commands.registerCommand("litestep.gitCloneProject", async () => {
      await cloneProjectFromGinnung(context);
    }),
    vscode.commands.registerCommand("litestep.gitPull", async () => {
      await syncWorkspaceWithGinnung("pull");
    }),
    vscode.commands.registerCommand("litestep.gitPush", async () => {
      await syncWorkspaceWithGinnung("push");
    }),
    vscode.commands.registerCommand("litestep.gitUnlinkRemote", async () => {
      await unlinkWorkspaceFromGinnung();
    }),
    vscode.window.registerTreeDataProvider("litestep.statusView", sidebarProvider),
    vscode.languages.registerCodeLensProvider(
      [
        { language: "python" },
        { pattern: "**/*.ifc" },
      ],
      codeLensProvider
    ),
    vscode.languages.registerHoverProvider({ language: "python" }, hoverProvider),
    vscode.window.registerFileDecorationProvider(decorationProvider),
    vscode.workspace.onDidChangeTextDocument((e) => {
      if (e.document.languageId === "python") {
        clearCache();
      }
    })
  );

  console.log("[Lite-STEP] Extension activated");
}

// ── Deactivation ───────────────────────────────────────────

export function deactivate() {
  if (server) {
    server.dispose();
  }
  console.log("[Lite-STEP] Extension deactivated");
}

// ── Helpers ────────────────────────────────────────────────

/** Shown when Push finds no page connected: nothing is queued (protocol 1.2). */
const NOT_CONNECTED =
  "Lite-STEP: no web app is connected, so nothing was pushed. Open the web app, choose VS Code in its connection menu, then push again.";

function getWorkspaceRoot(): string {
  if (vscode.workspace.workspaceFolders && vscode.workspace.workspaceFolders.length > 0) {
    return vscode.workspace.workspaceFolders[0].uri.fsPath;
  }
  return process.cwd();
}

function getTimestampFolder(): string {
  const now = new Date();
  const pad = (n: number) => n.toString().padStart(2, "0");
  const year = now.getFullYear();
  const month = pad(now.getMonth() + 1);
  const day = pad(now.getDate());
  const hours = pad(now.getHours());
  const minutes = pad(now.getMinutes());
  const seconds = pad(now.getSeconds());
  return `litestep-${year}${month}${day}-${hours}${minutes}${seconds}`;
}

function resolveTargetFile(uri?: vscode.Uri): string | undefined {
  if (uri) {
    return uri.fsPath;
  }

  const editor = vscode.window.activeTextEditor;
  if (editor) {
    const fsPath = editor.document.uri.fsPath.toLowerCase();
    if (fsPath.endsWith(".py") || fsPath.endsWith(".ifc")) {
      return editor.document.uri.fsPath;
    }
  }

  // Fallback to checking workspace root for output.py or output.ifc
  const root = getWorkspaceRoot();
  const outputPy = path.join(root, "output.py");
  if (fs.existsSync(outputPy)) {
    return outputPy;
  }
  const outputIfc = path.join(root, "output.ifc");
  if (fs.existsSync(outputIfc)) {
    return outputIfc;
  }

  return undefined;
}

async function previewFile(
  filePath: string,
  extensionUri: vscode.Uri
): Promise<void> {
  const ext = path.extname(filePath).toLowerCase();
  const baseName = path.basename(filePath);

  if (ext === ".ifc") {
    const ifcData = await readIfcFile(filePath);
    PreviewPanel.show(extensionUri, ifcData, baseName);
    return;
  }

  if (ext === ".py") {
    // Compile Lite-STEP first for local 3D preview
    await vscode.window.withProgress(
      {
        location: vscode.ProgressLocation.Notification,
        title: `Compiling ${baseName}…`,
        cancellable: false,
      },
      async () => {
        const result = await compileLiteStep(filePath);
        if (result.success) {
          const ifcData = await readIfcFile(result.ifcPath);
          PreviewPanel.show(extensionUri, ifcData, baseName);
        } else {
          vscode.window.showErrorMessage(
            `Lite-STEP compilation failed:\n${result.stderr}`
          );
        }
      }
    );
  }
}

/** The folder's name, or the script's when it is generic (output.py). */
function defaultProjectName(filePath: string): string {
  const stem = path.basename(filePath, path.extname(filePath));
  return stem === "output" ? path.basename(path.dirname(filePath)) : stem;
}

/**
 * Send the model to the connected Ginnung page(s): replacing the current
 * project's model, or, with `newProjectName`, into a new project.
 */
function sendToWeb(pyContent: string, ifcContent: string, newProjectName?: string): void {
  if (newProjectName === undefined) {
    if (!server.pushModel(pyContent, ifcContent, "output.py", "output.ifc")) {
      vscode.window.showWarningMessage(NOT_CONNECTED);
      return;
    }
    vscode.window.showInformationMessage("Lite-STEP: sent 'output.py' and 'output.ifc' to Ginnung.");
    return;
  }
  const result = server.pushAsNewProject(pyContent, ifcContent, newProjectName, "output.py", "output.ifc");
  if (result === "not-connected") {
    vscode.window.showWarningMessage(NOT_CONNECTED);
  } else if (result === "unsupported") {
    vscode.window.showWarningMessage(
      "Lite-STEP: the connected Ginnung page cannot open projects. Update the page (reload it), or use Push Model to Web to replace the current project's model."
    );
  } else {
    vscode.window.showInformationMessage(
      `Lite-STEP: asked Ginnung to open project '${newProjectName}'; the model follows when it has loaded.`
    );
  }
}

async function pushFileToWeb(filePath: string, newProjectName?: string): Promise<void> {
  const ext = path.extname(filePath).toLowerCase();
  const baseName = path.basename(filePath);

  if (ext === ".py") {
    await vscode.window.withProgress(
      {
        location: vscode.ProgressLocation.Notification,
        title: `Compiling ${baseName} and pushing to Web App…`,
        cancellable: false,
      },
      async () => {
        const compResult = await compileLiteStep(filePath);
        if (!compResult.success) {
          vscode.window.showErrorMessage(
            `Lite-STEP compilation failed before pushing to Web App:\n${compResult.stderr}`
          );
          return;
        }

        const pyContent = fs.readFileSync(filePath, "utf-8");
        const ifcContent = fs.readFileSync(compResult.ifcPath, "utf-8");
        sendToWeb(pyContent, ifcContent, newProjectName);
      }
    );
  }

  if (ext === ".ifc") {
    const ifcContent = fs.readFileSync(filePath, "utf-8");
    const pyCandidate = path.join(
      path.dirname(filePath),
      `${path.basename(filePath, ".ifc")}.py`
    );
    const workspacePy = path.join(getWorkspaceRoot(), "output.py");

    let pyContent = "";
    if (fs.existsSync(pyCandidate)) {
      pyContent = fs.readFileSync(pyCandidate, "utf-8");
    } else if (fs.existsSync(workspacePy)) {
      pyContent = fs.readFileSync(workspacePy, "utf-8");
    }

    sendToWeb(pyContent, ifcContent, newProjectName);
  }
}

function findBlendPath(filePath: string): string | undefined {
  const repoRoot = findLiteStepRepo(filePath);
  const candidates = [
    path.join(path.dirname(filePath), "model.blend"),
    path.join(path.dirname(filePath), "..", "model.blend"),
    path.join(repoRoot, "lite_step", "assets", "model.blend"),
    path.join(repoRoot, "assets", "model.blend"),
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) {
      return c;
    }
  }
  return undefined;
}

async function pushFileToBlender(filePath: string): Promise<void> {
  const config = vscode.workspace.getConfiguration("litestep");
  const port = config.get<number>("blenderPort", 9876);
  const ext = path.extname(filePath).toLowerCase();
  const baseName = path.basename(filePath);
  const blendPath = findBlendPath(filePath);

  if (ext === ".ifc") {
    const buffer = fs.readFileSync(filePath);
    await vscode.window.withProgress(
      {
        location: vscode.ProgressLocation.Notification,
        title: `Pushing ${baseName} to Blender…`,
        cancellable: false,
      },
      async () => {
        const sidecar = filePath.replace(/\.ifc$/i, ".surfaces.json");
        const result = await pushIfcToBlender(buffer, baseName, port, 10000, blendPath,
          sidecar !== filePath && fs.existsSync(sidecar) ? sidecar : undefined, blenderProof());
        if (result.success) {
          vscode.window.showInformationMessage(`Lite-STEP: ${result.message}`);
        } else {
          vscode.window.showErrorMessage(`Lite-STEP: ${result.message}`);
        }
      }
    );
    return;
  }

  if (ext === ".py") {
    await vscode.window.withProgress(
      {
        location: vscode.ProgressLocation.Notification,
        title: `Compiling ${baseName} and pushing to Blender…`,
        cancellable: false,
      },
      async () => {
        const compResult = await compileLiteStep(filePath);
        if (!compResult.success) {
          vscode.window.showErrorMessage(
            `Lite-STEP compilation failed before pushing to Blender:\n${compResult.stderr}`
          );
          return;
        }

        const ifcBuffer = fs.readFileSync(compResult.ifcPath);
        const ifcName = `${path.basename(filePath, ".py")}.ifc`;
        // The compile writes the surfaces sidecar beside the IFC when the model has textured materials.
        const sidecar = compResult.ifcPath.replace(/\.ifc$/i, ".surfaces.json");
        const result = await pushIfcToBlender(ifcBuffer, ifcName, port, 10000, blendPath,
          fs.existsSync(sidecar) ? sidecar : undefined, blenderProof());
        if (result.success) {
          vscode.window.showInformationMessage(`Lite-STEP: ${result.message}`);
        } else {
          vscode.window.showErrorMessage(`Lite-STEP: ${result.message}`);
        }
      }
    );
  }
}

// ── Ginnung native app ─────────────────────────────────────

const nativeLog = vscode.window.createOutputChannel("Lite-STEP: Ginnung Native");

function nativeSettings(): { port: number; nativePath: string; godotPath: string; python: string; noDatum: boolean } {
  const cfg = vscode.workspace.getConfiguration("litestep");
  const s = {
    port: cfg.get<number>("nativePort", DEFAULT_NATIVE_PORT),
    nativePath: cfg.get<string>("nativePath", "").trim(),
    godotPath: cfg.get<string>("godotPath", "").trim(),
    python: cfg.get<string>("pythonPath", "python").trim() || "python",
    noDatum: false,
  };
  if (s.nativePath) return s;
  // No checkout set here: the Datum chosen with `lite-step datum setup`, the same one the command line uses.
  const file = path.join(getGinnungConfigDir(), "datum.json");
  if (!fs.existsSync(file)) return s;
  try {
    const choice = parseDatumChoice(fs.readFileSync(file, "utf-8"), file);
    if (choice.kind === "source") {
      s.nativePath = choice.path;
      if (!s.godotPath && choice.godot) s.godotPath = choice.godot;
    } else if (choice.kind === "none") {
      s.noDatum = true;
    } else {
      nativeLog.appendLine(`warning: ${file} names an ${choice.kind} Datum at ${choice.path}; it cannot be started from here yet (a local Datum source can)`);
    }
  } catch (e: any) {
    nativeLog.appendLine(`warning: ${e?.message ?? e}`);
  }
  return s;
}

/** Starts the app from the configured checkout and resolves once it listens. */
function startNativeApp(s: ReturnType<typeof nativeSettings>): Promise<void> {
  let liteStepPath: string | undefined;
  try {
    liteStepPath = findLiteStepRepo();
  } catch (e: any) {
    nativeLog.appendLine(`warning: no lite-step checkout found (${e?.message ?? e}); the app's builder will look for its own`);
  }
  const start = nativeStartCommand({ nativePath: s.nativePath, python: s.python, port: s.port, liteStepPath, godotPath: s.godotPath || undefined });
  const envText = Object.entries(start.env).map(([k, v]) => k + "=" + v).join(" ");
  nativeLog.appendLine(`starting: ${start.command} ${start.args.join(" ")} (in ${s.nativePath}; ${envText})`);
  return new Promise((resolve, reject) => {
    execFile(start.command, start.args, { cwd: s.nativePath, env: { ...process.env, ...start.env }, timeout: 180000, windowsHide: true },
      (err, stdout, stderr) => {
        if (stdout.trim()) nativeLog.appendLine(stdout.trim());
        if (stderr.trim()) nativeLog.appendLine(stderr.trim());
        if (err) {
          return reject(new Error(`could not start the Ginnung native app: ${stderr.trim().split(/\r?\n/).pop() || err.message}`));
        }
        resolve();
      });
  });
}

/**
 * How this extension proves who it is to Datum (native-control 0.34): a ticket from this computer's lite-step
 * sign-in when Datum is signed in, else Datum's local secret file. A failure here falls back, logged; Datum
 * refusing is an error the caller shows.
 */
/** How a push to Blender proves who this is (local-bridge 2.0): this computer's sign-in, else the local secret. */
function blenderProof(): ClientProof {
  return {
    ticket: (api, device, nonce) => localTicket(authRunner(), api, device, nonce),
    log: (line) => console.log(`[Lite-STEP] ${line}`),
  };
}

function nativeProof(): LocalProof {
  return {
    ticket: (api, device, nonce) => localTicket(authRunner(), api, device, nonce),
    log: (line) => nativeLog.appendLine(line),
  };
}

/** A session with the app, starting it first when it is not running and a checkout is configured. */
async function nativeSession(): Promise<NativeSession | undefined> {
  const s = nativeSettings();
  try {
    return await NativeSession.connect(s.port, 2500, nativeProof());
  } catch (error_: any) {
    const first = error_ as Error;
    nativeLog.appendLine(`not reachable on port ${s.port}: ${first.message}`);
    if (s.noDatum) {
      vscode.window.showWarningMessage(
        `Lite-STEP: ${first.message} You chose to work without Ginnung Datum, so models cannot be shown in it. ` +
        "Run `lite-step datum setup` to choose one, or start Datum yourself on port " + s.port + ".");
      return undefined;
    }
    if (!s.nativePath) {
      vscode.window.showErrorMessage(
        `Lite-STEP: ${first.message} Start the Ginnung native app with its control port ${s.port} ` +
        "(`ginnung-native run --port " + s.port + "`), run `lite-step datum setup`, or set `litestep.nativePath` to a Datum source so it can be started from here.");
      return undefined;
    }
    if (!fs.existsSync(path.join(s.nativePath, "tools", "ginnung_native"))) {
      vscode.window.showErrorMessage(`Lite-STEP: \`litestep.nativePath\` (${s.nativePath}) is not a Datum source: it has no tools/ginnung_native.`);
      return undefined;
    }
    try {
      await vscode.window.withProgress(
        { location: vscode.ProgressLocation.Notification, title: "Starting the Ginnung native app…", cancellable: false },
        () => startNativeApp(s));
      return await NativeSession.connect(s.port, 10000, nativeProof());
    } catch (e: any) {
      nativeLog.appendLine(`start failed: ${e.message}`);
      vscode.window.showErrorMessage(`Lite-STEP: ${e.message} (details in the "Lite-STEP: Ginnung Native" output)`);
      return undefined;
    }
  }
}

function showNativeError(e: unknown): void {
  const message = e instanceof Error ? e.message : String(e);
  nativeLog.appendLine(`refused or failed: ${message}`);
  if (e instanceof NativeCommandError && e.code === "user_active") {
    vscode.window.showWarningMessage("Lite-STEP: someone is using the view in the native app right now. Try again when it is still.");
  } else if (e instanceof NativeCommandError && e.code === "build_failed") {
    const tail = typeof e.detail.tail === "string" ? e.detail.tail : "";
    if (tail) nativeLog.appendLine(tail);
    nativeLog.show(true);
    const stage = typeof e.detail.stage === "string" ? e.detail.stage : "?";
    vscode.window.showErrorMessage(`Lite-STEP: the project did not build (${stage}): ${e.message}`);
  } else {
    vscode.window.showErrorMessage(`Lite-STEP: ${message}`);
  }
}

function warnRefused(refused: RefusedRecord[]): void {
  if (!refused.length) return;
  for (const r of refused) nativeLog.appendLine(`warning: ${r.file} refused at '${r.at}': ${r.reason}`);
  const list = refused.map((r) => path.basename(path.dirname(r.file)) + "/" + path.basename(r.file) + " (" + r.at + ": " + r.reason + ")").join("; ");
  const head = refused.length === 1
    ? "1 file beside the model broke its contract and is not shown"
    : `${refused.length} files beside the model broke their contract and are not shown`;
  vscode.window.showWarningMessage(`Lite-STEP: ${head}: ${list}`);
}

/** The project the command is about: the given file's, the active editor's, else the first workspace folder's. */
function projectForNative(uri?: vscode.Uri): GinnungProject | null {
  const starts = [uri?.fsPath, vscode.window.activeTextEditor?.document.uri.fsPath,
    ...(vscode.workspace.workspaceFolders ?? []).map((f) => f.uri.fsPath)];
  for (const start of starts) {
    if (!start) continue;
    const dir = fs.existsSync(start) && fs.statSync(start).isDirectory() ? start : path.dirname(start);
    const project = findGinnungProject(dir);
    if (project) return project;
  }
  return null;
}

async function openProjectInNative(uri?: vscode.Uri): Promise<void> {
  let project: GinnungProject | null;
  try {
    project = projectForNative(uri);
  } catch (e: any) {
    vscode.window.showErrorMessage(`Lite-STEP: ${e.message}`);
    return;
  }
  if (!project) {
    vscode.window.showWarningMessage("Lite-STEP: no Ginnung project here: no `ginnung.json` in this folder or above it.");
    return;
  }
  const session = await nativeSession();
  if (!session) return;
  try {
    const opened = await vscode.window.withProgress(
      { location: vscode.ProgressLocation.Notification, title: `Opening ${project.name ?? project.projectId} in the Ginnung native app…`, cancellable: false },
      // A first open compiles the model; the app allows 30 minutes for that.
      async (): Promise<ProjectOpened> => asProjectOpened(await session.call("project.open", { repo: project.dir }, 31 * 60 * 1000)));
    nativeLog.appendLine(`project.open ${project.dir}: ${JSON.stringify(opened)}`);
    for (const ref of opened.unresolvedRefs) nativeLog.appendLine(`warning: large file not fetched (no GINNUNG_TOKEN): ${ref}`);
    if (opened.unresolvedRefs.length) {
      vscode.window.showWarningMessage(`Lite-STEP: ${opened.unresolvedRefs.length} large file(s) were not fetched (the app has no GINNUNG_TOKEN): ${opened.unresolvedRefs.join(", ")}`);
    }
    warnRefused(opened.discovered.refused);
    vscode.window.showInformationMessage(`Lite-STEP: opened ${describeOpened(opened)}`);
  } catch (e) {
    showNativeError(e);
  } finally {
    session.close();
  }
}

async function showEvidenceInNative(): Promise<void> {
  const session = await nativeSession();
  if (!session) return;
  try {
    const listed = asEvidenceList(await session.call("evidence.list"));
    warnRefused(listed.refused);
    if (!listed.scenes.length) {
      vscode.window.showInformationMessage("Lite-STEP: the project open in the native app has no evidence scenes (model/evidence/, or project/evidence/ in a project/ repository). Open the project there first.");
      return;
    }
    const pick = await vscode.window.showQuickPick(
      listed.scenes.map((s) => ({ label: s.id, description: s.claim.text, detail: s.stale ? "Measured on an earlier model" : undefined })),
      { placeHolder: "Evidence scene to show in the native app" });
    if (!pick) return;
    const r = asEvidenceOpened(await session.call("evidence.open", { id: pick.label }));
    nativeLog.appendLine(`evidence.open ${pick.label}: ${JSON.stringify(r)}`);
    const missing = r.unresolvedRefs.length ? "; not in this model: " + r.unresolvedRefs.join(", ") : "";
    vscode.window.showInformationMessage(`Lite-STEP: showing ${pick.label}: ${r.points} points, ${r.measurements} measurement(s), ${r.frames} frame(s)${missing}`);
  } catch (e) {
    showNativeError(e);
  } finally {
    session.close();
  }
}

/** The scenario the command is about: the given or the open file, else one picked from the project's. */
async function pickScenario(uri?: vscode.Uri): Promise<string | undefined> {
  for (const file of [uri?.fsPath, vscode.window.activeTextEditor?.document.uri.fsPath]) {
    if (file && isScenarioPath(file)) return file;
  }
  // Every extension isScenarioPath accepts (.JSON on a case-sensitive disk), and only what it accepts.
  const found = (await vscode.workspace.findFiles("**/{model,project}/simulations/*.[jJ][sS][oO][nN]", "**/node_modules/**", 200))
    .filter((f) => isScenarioPath(f.fsPath));
  if (!found.length) {
    vscode.window.showWarningMessage("Lite-STEP: no scenario here. A scenario is a JSON file in model/simulations/ (project/simulations/ in a project/ repository; see `lite-step sim solvers` for what it may ask).");
    return undefined;
  }
  if (found.length === 1) return found[0].fsPath;
  const pick = await vscode.window.showQuickPick(
    found.map((f) => ({ label: path.basename(f.fsPath, ".json"), description: vscode.workspace.asRelativePath(f), file: f.fsPath })),
    { placeHolder: "Scenario to run" });
  return pick?.file;
}

/** Runs `lite-step sim run <scenario> --keep --json` and reads what it printed. */
function runSimProcess(scenario: string): Promise<ReturnType<typeof parseSimOutput>> {
  const python = vscode.workspace.getConfiguration("litestep").get<string>("pythonPath", "python").trim() || "python";
  let repo: string;
  try {
    repo = findLiteStepRepo(scenario);
  } catch (e: any) {
    return Promise.resolve({ ok: false, at: "", reason: `no lite-step checkout found (${e?.message ?? e}); set litestep.liteStepPath` });
  }
  const env = { ...process.env, PYTHONPATH: [repo, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter) };
  nativeLog.appendLine(`running: ${python} ${simRunArgs(scenario).join(" ")} (in ${repo})`);
  return new Promise((resolve) => {
    // A first run on a model reads its geometry (about a minute for a house); solvers state their own time limit.
    execFile(python, simRunArgs(scenario), { cwd: repo, env, timeout: 6 * 60 * 60 * 1000, maxBuffer: 64 * 1024 * 1024, windowsHide: true },
      (err, stdout, stderr) => {
        if (stderr.trim()) nativeLog.appendLine(stderr.trim());
        let code = 0;
        if (err) {
          const given: unknown = (err as { code?: unknown }).code;
          code = typeof given === "number" ? given : 1;
        }
        resolve(parseSimOutput(stdout, err && !stderr.trim() ? err.message : stderr, code));
      });
  });
}

async function playKeptResult(summary: SimSummary): Promise<void> {
  const session = await nativeSession();
  if (!session) return;
  try {
    const opened = await session.call("sim.open", { path: summary.kept ?? summary.folder });
    const runId = typeof opened.runId === "string" ? opened.runId : summary.runId;
    await session.call("sim.play", { runId, t: 0, speed: 1 });
    nativeLog.appendLine(`sim.play ${runId}`);
  } catch (e) {
    showNativeError(e);
  } finally {
    session.close();
  }
}

async function runSimulation(uri?: vscode.Uri): Promise<void> {
  const scenario = await pickScenario(uri);
  if (!scenario) return;
  const outcome = await vscode.window.withProgress(
    { location: vscode.ProgressLocation.Notification, title: `Running ${path.basename(scenario, ".json")}…`, cancellable: false },
    () => runSimProcess(scenario));
  if (!outcome.ok) {
    const where = outcome.at ? `${outcome.at}: ` : "";
    nativeLog.appendLine(`simulation refused or failed: ${where}${outcome.reason}`);
    vscode.window.showErrorMessage(`Lite-STEP: the simulation did not run. ${where}${outcome.reason}`);
    return;
  }
  const s = outcome.summary;
  nativeLog.appendLine(`simulation ${s.runId}: ${JSON.stringify(s.events)}`);
  if (s.unresolvedRefs.length) {
    vscode.window.showWarningMessage(`Lite-STEP: the result names elements this model lacks: ${s.unresolvedRefs.join(", ")}`);
  }
  const play = "Play in Ginnung Native";
  const choice = await vscode.window.showInformationMessage(`Lite-STEP: ${describeSim(s)} Method: ${s.method}.`, play);
  if (choice === play) await playKeptResult(s);
}

async function playSimulationInNative(): Promise<void> {
  const session = await nativeSession();
  if (!session) return;
  try {
    const listed = asSimResults(await session.call("sim.results"));
    warnRefused(listed.refused);
    if (!listed.results.length) {
      vscode.window.showInformationMessage("Lite-STEP: the project open in the native app has no simulation results (model/simulations/results/, or project/simulations/results/). Open the project there first.");
      return;
    }
    const pick = await vscode.window.showQuickPick(
      listed.results.map((r) => ({ label: r.title, description: `${r.level} · ${r.solver}`, detail: `${r.runId}, 0 to ${r.playableTo} s`, runId: r.runId })),
      { placeHolder: "Simulation result to play in the native app" });
    if (!pick) return;
    await session.call("sim.play", { runId: pick.runId, t: 0, speed: 1 });
    nativeLog.appendLine(`sim.play ${pick.runId}`);
    vscode.window.showInformationMessage(`Lite-STEP: playing ${pick.label} (${pick.description})`);
  } catch (e) {
    showNativeError(e);
  } finally {
    session.close();
  }
}

// ── Ginnung Git remote helpers ─────────────────────────────

function getConfiguredApiBaseUrl(): string {
  const raw = vscode.workspace.getConfiguration("litestep").get<string>("apiBaseUrl", DEFAULT_API_BASE_URL);
  try {
    return validateApiBaseUrl(raw || DEFAULT_API_BASE_URL);
  } catch {
    return DEFAULT_API_BASE_URL;
  }
}

function getConfiguredBcfBaseUrl(): string {
  const cfg = vscode.workspace.getConfiguration("litestep");
  try {
    return deriveBcfBaseUrl(getConfiguredApiBaseUrl(), cfg.get<string>("bcfBaseUrl", ""));
  } catch (err) {
    console.warn(`[Lite-STEP] litestep.bcfBaseUrl ignored: ${err instanceof Error ? err.message : String(err)}`);
    return deriveBcfBaseUrl(getConfiguredApiBaseUrl());
  }
}

/** Each open folder's `ginnung.json` (contract git-workspace): the project, none, or why it was refused. */
function getWorkspaceProjects(): Array<{ project: GinnungProject | null; error?: string }> {
  return (vscode.workspace.workspaceFolders ?? []).map((folder) => {
    try {
      return { project: findGinnungProject(folder.uri.fsPath) };
    } catch (err) {
      return { project: null, error: err instanceof Error ? err.message : String(err) };
    }
  });
}

/**
 * VS Code's own agent: the bundled stdio server, offered through the MCP
 * server definition API (VS Code 1.101+), run by VS Code's runtime as Node.
 * Older VS Code has no such API; the server is then set up by hand
 * ("Ginnung: Set Up Agent Issue Tools").
 */
function registerBcfMcpServer(context: vscode.ExtensionContext): void {
  const lm = (vscode as unknown as { lm?: Partial<typeof vscode.lm> }).lm;
  const McpStdio = (vscode as unknown as { McpStdioServerDefinition?: typeof vscode.McpStdioServerDefinition }).McpStdioServerDefinition;
  if (!lm?.registerMcpServerDefinitionProvider || !McpStdio) {
    console.log("[Lite-STEP] This VS Code has no MCP server API; use 'Ginnung: Set Up Agent Issue Tools' for your agent.");
    return;
  }
  const changed = new vscode.EventEmitter<void>();
  context.subscriptions.push(
    changed,
    vscode.workspace.onDidChangeConfiguration((e) => {
      if (e.affectsConfiguration("litestep.bcfAllowOtherProjects")) changed.fire();
    }),
    vscode.workspace.onDidChangeWorkspaceFolders(() => changed.fire()),
    lm.registerMcpServerDefinitionProvider("litestep.ginnungBcf", {
      onDidChangeMcpServerDefinitions: changed.event,
      // One server per open Ginnung project folder, so every project a nudge offers
      // to the agent has its tools; one unscoped server when none is open.
      provideMcpServerDefinitions: () => {
        const script = context.asAbsolutePath(path.join("out", "bcf-mcp.js"));
        const anyProject = vscode.workspace.getConfiguration("litestep").get<boolean>("bcfAllowOtherProjects", false);
        const define = (label: string, dir?: string) => {
          const env: Record<string, string> = { ELECTRON_RUN_AS_NODE: "1" };
          if (dir) env.GINNUNG_PROJECT_DIR = dir;
          if (anyProject) env.GINNUNG_BCF_ANY_PROJECT = "1";
          return new McpStdio(label, process.execPath, [script], env, "1.0.0");
        };
        const projects = getWorkspaceProjects()
          .map((f) => f.project)
          .filter((p): p is GinnungProject => p !== null);
        if (projects.length === 0) return [define("Ginnung issues (BCF)", vscode.workspace.workspaceFolders?.[0]?.uri.fsPath)];
        return projects.map((p) => define(`Ginnung issues (${p.bcf.projectId})`, p.dir));
      },
    })
  );
}

/**
 * Any other agent (Claude Code, ...): copy the server to a stable path, so an
 * extension update does not break the agent's configuration, and copy the
 * command that registers it.
 */
async function setUpAgentTools(context: vscode.ExtensionContext): Promise<void> {
  const source = context.asAbsolutePath(path.join("out", "bcf-mcp.js"));
  const dir = getGinnungConfigDir();
  const target = path.join(dir, "bcf-mcp.js");
  try {
    fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
    fs.copyFileSync(source, target);
  } catch (err) {
    vscode.window.showErrorMessage(`Ginnung: could not copy the issue tools to ${target}: ${err}`);
    return;
  }
  const anyProject = vscode.workspace.getConfiguration("litestep").get<boolean>("bcfAllowOtherProjects", false);
  const line = `claude mcp add --scope user ${anyProject ? "-e GINNUNG_BCF_ANY_PROJECT=1 " : ""}${MCP_SERVER_NAME} -- node "${target}"`;
  await vscode.env.clipboard.writeText(line);
  const token = await getClientToken();
  vscode.window.showInformationMessage(
    `Ginnung: issue tools copied to ${target}. Copied to the clipboard: ${line}` +
      (token ? "" : ' Then run "Ginnung: Sign In".')
  );
}

function getConfiguredRemoteName(): string {
  const raw = vscode.workspace.getConfiguration("litestep").get<string>("gitRemoteName", DEFAULT_REMOTE_NAME);
  try {
    return validateRemoteName(raw || DEFAULT_REMOTE_NAME);
  } catch {
    return DEFAULT_REMOTE_NAME;
  }
}

function resolveHelperCommand(context: vscode.ExtensionContext): string {
  const helperScriptPath = context.asAbsolutePath(path.join("out", "git-credential-ginnung.js"));
  const configuredNode = vscode.workspace.getConfiguration("litestep").get<string>("nodePath", "").trim();
  if (configuredNode) {
    return formatCredentialHelperCommand(configuredNode, helperScriptPath);
  }
  const fixedNodePaths =
    process.platform === "win32"
      ? [
          path.join(process.env.ProgramFiles || "C:\\Program Files", "nodejs", "node.exe"),
          path.join(process.env["ProgramFiles(x86)"] || "C:\\Program Files (x86)", "nodejs", "node.exe"),
        ]
      : ["/opt/homebrew/bin/node", "/usr/local/bin/node", "/usr/bin/node"];
  for (const candidate of fixedNodePaths) {
    if (fs.existsSync(candidate)) {
      return formatCredentialHelperCommand(candidate, helperScriptPath);
    }
  }
  return formatCredentialHelperCommand(process.execPath, helperScriptPath, {
    ELECTRON_RUN_AS_NODE: "1",
  });
}

// ── This computer's Ginnung sign-in (lite-step auth; contract device-auth) ──

let signInCache: { api: string; at: number; value: SignedInToken | null } | null = null;
const SIGN_IN_CACHE_MS = 60_000;

/** `lite-step auth` from this extension's settings: litestep.pythonPath and the lite-step checkout. */
function authRunner(): AuthRunner {
  const python = vscode.workspace.getConfiguration("litestep").get<string>("pythonPath", "python").trim() || "python";
  const repo = findLiteStepRepo();
  const runner = runnerFor(python, repo);
  if (!runner) {
    throw new Error(`no lite-step checkout with 'lite-step auth' at ${repo}: set litestep.liteStepPath`);
  }
  return runner;
}

/** The signed-in token for the configured API; null when not signed in. Throws when lite-step cannot be run. */
async function currentSignIn(force = false): Promise<SignedInToken | null> {
  const api = getConfiguredApiBaseUrl();
  if (!force && signInCache && signInCache.api === api && Date.now() - signInCache.at < SIGN_IN_CACHE_MS) {
    return signInCache.value;
  }
  let value: SignedInToken | null = null;
  try {
    value = await signedInToken(authRunner(), api);
  } catch (err) {
    if (!(err instanceof NotSignedIn)) {
      signInCache = null;
      throw err;
    }
    if (err.refused) void vscode.window.showWarningMessage(`Ginnung: ${err.message}`);
  }
  signInCache = { api, at: Date.now(), value };
  return value;
}

/** The token, or undefined when not signed in; a failure to ask lite-step is logged, never silent. */
async function getClientToken(): Promise<string | undefined> {
  try {
    return (await currentSignIn())?.token;
  } catch (err) {
    console.warn(`[Lite-STEP] could not read this computer's Ginnung sign-in: ${err instanceof Error ? err.message : err}`);
    return undefined;
  }
}

async function signInToGinnung(): Promise<boolean> {
  let runner: AuthRunner;
  try {
    runner = authRunner();
  } catch (err) {
    vscode.window.showErrorMessage(`Ginnung sign-in: ${err instanceof Error ? err.message : String(err)}`);
    return false;
  }
  const api = getConfiguredApiBaseUrl();
  return vscode.window.withProgress(
    { location: vscode.ProgressLocation.Notification, title: "Ginnung: signing in", cancellable: true },
    async (progress, cancel) => {
      const handle = startSignIn(runner, { api, kind: "vscode" }, {
        onCode: (code, uri) => {
          progress.report({ message: `approve the code ${code} in your browser` });
          void vscode.env.openExternal(vscode.Uri.parse(uri));
          void vscode.window
            .showInformationMessage(`Ginnung: check that the browser shows the code ${code}, then approve it.`, "Open the page again")
            .then((choice) => {
              if (choice) void vscode.env.openExternal(vscode.Uri.parse(uri));
            });
        },
      });
      cancel.onCancellationRequested(() => handle.cancel());
      try {
        const s = await handle.done;
        signInCache = null;
        sidebarProvider.refresh();
        vscode.window.showInformationMessage(
          `Ginnung: signed in as ${s.email}. This computer is "${s.deviceName}" in Connected apps; the terminal and Blender use the same sign-in.`
        );
        return true;
      } catch (err) {
        if (!cancel.isCancellationRequested) {
          vscode.window.showErrorMessage(`Ginnung sign-in failed: ${err instanceof Error ? err.message : String(err)}`);
        }
        return false;
      }
    }
  );
}

async function signOutOfGinnung(): Promise<void> {
  try {
    const out = await signOut(authRunner(), getConfiguredApiBaseUrl());
    signInCache = null;
    sidebarProvider.refresh();
    vscode.window.showInformationMessage(
      out.wasSignedIn ? "Ginnung: signed out on this computer (the terminal and Blender too)." : "Ginnung: this computer was not signed in."
    );
    if (out.warning) vscode.window.showWarningMessage(`Ginnung: ${out.warning}`);
  } catch (err) {
    vscode.window.showErrorMessage(`Ginnung sign-out failed: ${err instanceof Error ? err.message : String(err)}`);
  }
}

/** The pasted token and the broker's file are from before the sign-in; remove both, once, and say so. */
async function retireLegacyCredentials(context: vscode.ExtensionContext): Promise<void> {
  try {
    fs.rmSync(getLegacyBrokerFilePath(), { force: true });
  } catch (err) {
    console.warn(`[Lite-STEP] could not remove the old ~/.ginnung/git-broker.json: ${err}`);
  }
  const legacy = await context.secrets.get(LEGACY_TOKEN_SECRET_KEY);
  if (!legacy) return;
  await context.secrets.delete(LEGACY_TOKEN_SECRET_KEY);
  const choice = await vscode.window.showInformationMessage(
    "Ginnung: VS Code now uses this computer's Ginnung sign-in, shared with the terminal and Blender. The pasted client token was removed from VS Code (revoke it in Connected apps). Sign in once to go on.",
    "Sign In"
  );
  if (choice) await signInToGinnung();
}

/** The signed-in token, offering to sign in when there is none. */
async function ensureClientToken(): Promise<string | undefined> {
  const existing = await getClientToken();
  if (existing) return existing;
  const choice = await vscode.window.showInformationMessage("Ginnung: this computer is not signed in.", "Sign In");
  if (!choice || !(await signInToGinnung())) return undefined;
  return getClientToken();
}

async function getWorkspaceGitLink(): Promise<GinnungRemoteLink | null> {
  const folders = vscode.workspace.workspaceFolders;
  if (!folders || folders.length === 0) return null;
  return readGinnungRemoteLink(folders[0].uri.fsPath);
}

async function promptProjectId(initialValue = "P0001"): Promise<string | undefined> {
  const entered = await vscode.window.showInputBox({
    title: "Ginnung Project ID",
    prompt: "Enter canonical project ID (e.g. P0001, P0002, or default)",
    value: initialValue,
    ignoreFocusOut: true,
    validateInput: (val) => {
      try {
        validateProjectId(val);
        return null;
      } catch (err) {
        return err instanceof Error ? err.message : "Invalid project ID";
      }
    },
  });
  return entered === undefined ? undefined : validateProjectId(entered);
}

async function linkWorkspaceToGinnung(context: vscode.ExtensionContext): Promise<void> {
  const folders = vscode.workspace.workspaceFolders;
  if (!folders || folders.length === 0) {
    vscode.window.showWarningMessage("Open a workspace folder first before linking a Ginnung Git remote.");
    return;
  }
  const clientToken = await ensureClientToken();
  if (!clientToken) return;

  const existingLink = await getWorkspaceGitLink();
  const projectId = await promptProjectId(existingLink?.projectId || "P0001");
  if (!projectId) return;

  const remoteName = await vscode.window.showInputBox({
    title: "Git Remote Name",
    prompt: "Name of the Ginnung Git remote (leaves 'origin' untouched)",
    value: existingLink?.remoteName || getConfiguredRemoteName(),
    ignoreFocusOut: true,
    validateInput: (val) => {
      try {
        validateRemoteName(val);
        return null;
      } catch (err) {
        return err instanceof Error ? err.message : "Invalid remote name";
      }
    },
  });
  if (remoteName === undefined) return;

  const apiBaseUrl = getConfiguredApiBaseUrl();
  const helperCommand = resolveHelperCommand(context);

  try {
    const link = await vscode.window.withProgress(
      {
        location: vscode.ProgressLocation.Notification,
        title: `Linking remote '${remoteName}' to ${projectId}…`,
        cancellable: false,
      },
      async () => {
        const repoRoot = await ensureGitRepo(folders[0].uri.fsPath);
        const minted = await mintGitToken(apiBaseUrl, clientToken, {
          target: "project",
          projectId,
          scope: "write",
        });
        return configureGinnungRemote({
          repoRoot,
          remoteName,
          remoteUrl: minted.remote,
          projectId,
          apiBaseUrl,
          helperCommand,
          scope: "write",
        });
      }
    );
    sidebarProvider.refresh();
    vscode.window.showInformationMessage(
      `Ginnung Git: linked remote '${link.remoteName}' (${link.projectId}). Use 'git push ${link.remoteName} main' or 'Pull from Ginnung'.`
    );
  } catch (err) {
    vscode.window.showErrorMessage(
      `Ginnung Git link failed: ${err instanceof Error ? err.message : String(err)}`
    );
  }
}

async function cloneProjectFromGinnung(context: vscode.ExtensionContext): Promise<void> {
  const clientToken = await ensureClientToken();
  if (!clientToken) return;

  const projectId = await promptProjectId("P0001");
  if (!projectId) return;

  const picked = await vscode.window.showOpenDialog({
    canSelectFolders: true,
    canSelectFiles: false,
    canSelectMany: false,
    openLabel: "Select parent folder for clone",
  });
  if (!picked || picked.length === 0) return;

  const targetDir = path.join(picked[0].fsPath, `ginnung-${projectId}`);
  const remoteName = getConfiguredRemoteName();
  const apiBaseUrl = getConfiguredApiBaseUrl();
  const helperCommand = resolveHelperCommand(context);

  try {
    const link = await vscode.window.withProgress(
      {
        location: vscode.ProgressLocation.Notification,
        title: `Cloning Ginnung ${projectId}…`,
        cancellable: false,
      },
      async () => {
        const minted = await mintGitToken(apiBaseUrl, clientToken, {
          target: "project",
          projectId,
          scope: "write",
        });
        return cloneGinnungProject({
          targetDir,
          remoteUrl: minted.remote,
          token: minted.token,
          remoteName,
          projectId,
          apiBaseUrl,
          helperCommand,
          scope: "write",
        });
      }
    );
    const openNow = await vscode.window.showInformationMessage(
      `Ginnung Git: cloned ${link.projectId} with remote '${link.remoteName}'. Open folder now?`,
      "Open Folder",
      "Stay Here"
    );
    if (openNow === "Open Folder") {
      await vscode.commands.executeCommand("vscode.openFolder", vscode.Uri.file(targetDir));
    }
  } catch (err) {
    vscode.window.showErrorMessage(
      `Ginnung Git clone failed: ${err instanceof Error ? err.message : String(err)}`
    );
  }
}

async function syncWorkspaceWithGinnung(direction: "pull" | "push"): Promise<void> {
  const link = await getWorkspaceGitLink();
  if (!link) {
    vscode.window.showWarningMessage(
      "This workspace is not linked to a Ginnung Git remote. Run 'Ginnung Git: Link Remote to Workspace' first."
    );
    return;
  }

  try {
    await vscode.window.withProgress(
      {
        location: vscode.ProgressLocation.Notification,
        title:
          direction === "pull"
            ? `Pulling from '${link.remoteName}'…`
            : `Pushing to '${link.remoteName}'…`,
        cancellable: false,
      },
      async () => {
        if (direction === "pull") {
          await gitPullFromRemote(link.repoRoot, link.remoteName);
        } else {
          await gitPushToRemote(link.repoRoot, link.remoteName);
        }
      }
    );
    vscode.window.showInformationMessage(
      direction === "pull"
        ? `Ginnung Git: pulled latest from '${link.remoteName}'.`
        : `Ginnung Git: pushed commits to '${link.remoteName}'.`
    );
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (direction === "push" && /non-fast-forward|fetch first|rejected/i.test(msg)) {
      vscode.window.showErrorMessage(
        `Ginnung Git push rejected (remote '${link.remoteName}' has newer commits). Pull first, resolve any conflict, then push again.`
      );
      return;
    }
    vscode.window.showErrorMessage(`Ginnung Git ${direction} failed: ${msg}`);
  }
}

async function unlinkWorkspaceFromGinnung(): Promise<void> {
  const link = await getWorkspaceGitLink();
  const root = link?.repoRoot ?? (await findGitRepoRoot(getWorkspaceRoot()));
  if (!link || !root) {
    vscode.window.showInformationMessage("Workspace is not linked to a Ginnung Git remote.");
    return;
  }

  const choice = await vscode.window.showQuickPick(
    [
      { label: `Remove helper config and remote '${link.remoteName}'`, removeRemote: true },
      { label: "Remove helper config only (keep Git remote URL)", removeRemote: false },
    ],
    { title: "Unlink Ginnung Git Remote" }
  );
  if (!choice) return;

  await unlinkGinnungRemote(root, { removeRemote: choice.removeRemote });
  sidebarProvider.refresh();
  vscode.window.showInformationMessage(
    `Ginnung Git: unlinked '${link.remoteName}' (${choice.removeRemote ? "remote removed" : "remote URL kept"}).`
  );
}
