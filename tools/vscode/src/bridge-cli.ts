/**
 * The extension's real bridge server, run without VS Code.
 *
 * For tests that drive the whole chain from a browser (static-apps e2e,
 * `local-bridge-vscode.spec.ts`): the same `LiteStepServer`, origin rules,
 * handshake and batches as the extension, with VS Code's status bar,
 * settings and editor replaced by lines on stdin and stdout.
 *
 *   node out/bridge-cli.js --port 9877 --allow https://app.example.com
 *
 * stdout, one JSON object per line:
 *   {"event":"listening","port":9877}
 *   {"event":"status","text":"...","tooltip":"..."}
 *   {"event":"warn"|"error","message":"..."}
 *   {"event":"received","filename":"output.py","sizeBytes":5,"content":"..."}
 *   {"event":"pushed","ok":true}                       after push
 *   {"event":"pushed-new","result":"sent"|"not-connected"|"unsupported"}
 *   {"event":"issue","project":"P0003","topic":"…","bcfBaseUrl":"…","title":"…"}  a valid issue.submitted
 *
 * stdin, one JSON object per line:
 *   {"cmd":"push","py":"...","ifc":"..."}                  Push (replace the current project's model)
 *   {"cmd":"push-new","py":"...","ifc":"...","name":"..."}  Push as New Project
 *   {"cmd":"stop"}
 *
 * Received files are reported, never written to disk.
 */
import * as readline from "node:readline";
import { LiteStepServer, type ServerHost } from "./server";
import { BridgeProofListener } from "./bridge-proof";
import { computerAccount, resolveRunner, verifyTicket } from "./ginnung-auth";

function emit(event: Record<string, unknown>): void {
  process.stdout.write(JSON.stringify(event) + "\n");
}

function parseArgs(argv: string[]): { port: number; allow: string[] } {
  let port = 9877;
  const allow: string[] = [];
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--port") {
      port = Number(argv[++i]);
    } else if (argv[i] === "--allow") {
      allow.push(argv[++i]);
    } else {
      throw new Error(`unknown argument ${JSON.stringify(argv[i])}`);
    }
  }
  if (!Number.isInteger(port) || port <= 0) {
    throw new Error("--port needs a number");
  }
  return { port, allow };
}

function main(): void {
  const { port, allow } = parseArgs(process.argv.slice(2));
  // Server logs go to stderr so stdout stays one event per line.
  console.log = (...args: unknown[]) => process.stderr.write(args.map(String).join(" ") + "\n");
  console.warn = console.log;

  // As the extension: a local program proves who it is (local-bridge 2.0) with this computer's sign-in or the
  // secret file (~/.ginnung/vscode/bridge-<port>.json, or under GINNUNG_CONFIG_DIR).
  const needRunner = () => {
    const runner = resolveRunner();
    if (!runner) throw new Error("lite-step is not set up on this computer (no ~/.ginnung/lite-step.json)");
    return runner;
  };
  const localProof = new BridgeProofListener("vscode", {
    account: () => computerAccount(needRunner()),
    verify: (api, ticket, nonce) => verifyTicket(needRunner(), api, ticket, nonce),
    log: (line) => process.stderr.write(`[Lite-STEP] ${line}
`),
  });
  const host: ServerHost = {
    localProof,
    allowedOrigins: () => allow,
    warn: (message) => emit({ event: "warn", message }),
    error: (message) => emit({ event: "error", message }),
    showStatus: (text, tooltip) => {
      emit({ event: "status", text, tooltip });
      if (text.includes("Listening") && !announced) {
        announced = true;
        emit({ event: "listening", port });
      }
    },
  };
  let announced = false;

  const server = new LiteStepServer(host, port);
  server.onFileReceived = (file) => {
    emit({
      event: "received",
      id: file.id,
      filename: file.filename,
      sizeBytes: file.sizeBytes,
      content: file.data.toString("utf-8"),
    });
  };
  server.onIssueSubmitted = (issue) => {
    emit({ event: "issue", project: issue.project, topic: issue.topic, bcfBaseUrl: issue.bcfBaseUrl, title: issue.title });
  };
  server.start();

  const lines = readline.createInterface({ input: process.stdin });
  lines.on("line", (line) => {
    let cmd: { cmd?: string; py?: string; ifc?: string; name?: string };
    try {
      cmd = JSON.parse(line);
    } catch {
      emit({ event: "error", message: `not JSON: ${line.slice(0, 80)}` });
      return;
    }
    if (cmd.cmd === "push") {
      emit({ event: "pushed", ok: server.pushModel(cmd.py ?? "", cmd.ifc ?? "") });
    } else if (cmd.cmd === "push-new") {
      emit({ event: "pushed-new", result: server.pushAsNewProject(cmd.py ?? "", cmd.ifc ?? "", cmd.name ?? "") });
    } else if (cmd.cmd === "stop") {
      server.stop();
      process.exit(0);
    } else {
      emit({ event: "error", message: `unknown command ${JSON.stringify(cmd.cmd)}` });
    }
  });
  lines.on("close", () => {
    server.stop();
    process.exit(0);
  });
}

main();
